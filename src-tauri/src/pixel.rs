//! Pixel reading for the vision layer: capture a rectangle as RGBA, answer questions about single
//! pixels, compare a rectangle against the previous capture of the same rectangle, and hand the
//! result out as a real PNG.
//!
//! Everything here is `std` plus Win32 declarations written the same way `win.rs` and
//! `desktop_vision.rs` already write them (`#[link(name = "...")] extern "system"`), plus the
//! `flate2` the release already carries. No new crate: the PNG is assembled by hand out of the
//! chunks the format names (`IHDR`, `IDAT`, `IEND`) with zlib output from `flate2` and a CRC built
//! in this file.
//!
//! The capture path is Win32 GDI: `PrintWindow` with `PW_RENDERFULLCONTENT` for a window (that flag
//! is what makes a DirectComposition/WebView2 surface paint into the DC instead of coming out black),
//! and `BitBlt` of the screen DC for a bare rectangle. Both land in a top-down 32-bit DIB section, so
//! the bytes read back are the bytes the monitor showed.

/// A rectangle in physical desktop pixels, already clamped to what the desktop actually has.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

impl Rect {
    pub fn normalized(&self, w: i32, h: i32) -> Rect {
        let x = self.x.max(0).min(w.saturating_sub(1));
        let y = self.y.max(0).min(h.saturating_sub(1));
        Rect {
            x,
            y,
            width: self.width.max(1).min(w - x),
            height: self.height.max(1).min(h - y),
        }
    }

    /// The key the snapshot ledger stores this rectangle under. Two requests naming the same
    /// rectangle compare against the same previous capture, which is what a Pixel-Diff needs.
    pub fn key(&self) -> String {
        format!("{}:{}:{}:{}", self.x, self.y, self.width, self.height)
    }
}

/// One captured rectangle: RGBA, row-major, top-down.
pub struct Shot {
    pub width: i32,
    pub height: i32,
    /// Where the crop sits on the desktop, in painted pixels. A caller that names a screen coordinate
    /// needs this: without it a Pixel-Assert on a cropped rectangle reads the wrong pixel, and on a
    /// small crop it reads nothing at all.
    pub origin: (i32, i32),
    pub rgba: Vec<u8>,
    /// How the pixels were obtained, so a caller can tell a window render from a screen scrape.
    pub source: &'static str,
}

impl Shot {
    pub fn pixel(&self, x: i32, y: i32) -> Option<[u8; 4]> {
        if x < 0 || y < 0 || x >= self.width || y >= self.height {
            return None;
        }
        let at = ((y as usize) * self.width as usize + x as usize) * 4;
        self.rgba.get(at..at + 4).map(|p| [p[0], p[1], p[2], p[3]])
    }

    /// The pixel at a desktop coordinate, converted into this crop. Read only by the crop's own test,
    /// which is the proof that a screen coordinate lands on the right byte - AUDIT2-013 gates it to the
    /// test build rather than leaving it as an unused public method.
    #[cfg(test)]
    pub fn pixel_at_screen(&self, x: i32, y: i32) -> Option<[u8; 4]> {
        self.pixel(x - self.origin.0, y - self.origin.1)
    }
}

// The GDI+ file decoder. AUDIT2-013 took it out of the shipped binary because no door opened it; OS-019
// put the door back. An attached JPEG, GIF, BMP or WebP now reaches `picture_words` through
// `decode_picture` below and comes back as the same RGBA a PNG capture gives, so the Zero-LLM report
// describes the picture instead of apologising for its format. The decoder is a Windows path: GDI+ is
// part of the operating system, and off Windows the attachment reader still names the format it cannot
// open rather than describing pixels nobody read.
#[cfg(windows)]
mod gdiplus;
#[cfg(windows)]
pub(crate) use gdiplus::{decode_file as decode_picture, DEFAULT_LONG_EDGE as PICTURE_LONG_EDGE};
mod xray;

/// Close the one GDI+ instance this process raised for its picture attachments. The exit sweep calls it
/// after the window is gone; a decode still in flight holds the instance open and this answers `false`,
/// which is the honest "something is still reading" rather than a partial teardown. Off Windows there is
/// no instance to close, and the answer is the same `false`.
pub(crate) fn close_picture_reader() -> bool {
    #[cfg(windows)]
    {
        gdiplus::shut_down()
    }
    #[cfg(not(windows))]
    {
        false
    }
}
// The X-Ray report is the app's only Zero-LLM image read, so it is re-exported here: the attachment
// readers call one name for a screenshot or a video frame instead of reaching into this subtree.
pub(crate) use xray::{visual_x_ray};
// The way back in from a PNG file on disk, next to the encoder that writes one out: an attached picture
// has to be read before anything can describe it.
mod pngread;
pub(crate) use pngread::{png_pixels};

#[cfg(windows)]
mod win {
    use std::ffi::c_void;

    type HDC = *mut c_void;
    type HBITMAP = *mut c_void;
    type HWND = *mut c_void;

    /// `RECT` comes from `win_ffi`, which owns the one layout contract: four 32-bit ints.
    pub use crate::win_ffi::{DeleteDC, GetWindowRect, WinRect};

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct RgbQuad {
        pub blue: u8,
        pub green: u8,
        pub red: u8,
        pub alpha: u8,
    }

    #[repr(C)]
    pub struct BitmapInfo {
        pub size: u32,
        pub width: i32,
        pub height: i32,
        pub planes: u16,
        pub bit_count: u16,
        pub compression: u32,
        pub size_image: u32,
        pub x_pels: u32,
        pub y_pels: u32,
        pub colors: [RgbQuad; 4],
    }

    /// DirectComposition surfaces (WebView2, most modern app windows) only paint into a DC when this
    /// flag is set; without it `PrintWindow` returns a black rectangle.
    pub const PW_RENDERFULLCONTENT: u32 = 0x0002;
    const SRCCOPY: u32 = 0x00CC0020;
    const DIB_RGB_COLORS: u32 = 0;
    /// A negative DIB height means top-down rows, which is the order the RGBA buffer is read in.
    const BI_RGB: u32 = 0;

    #[link(name = "user32")]
    extern "system" {
        pub fn GetDC(hwnd: HWND) -> HDC;
        pub fn ReleaseDC(hwnd: HWND, dc: HDC) -> i32;
        pub fn PrintWindow(hwnd: HWND, dc: HDC, flags: u32) -> i32;
    }

    #[link(name = "gdi32")]
    extern "system" {
        pub fn CreateCompatibleDC(dc: HDC) -> HDC;
        pub fn CreateDIBSection(dc: HDC, info: *const BitmapInfo, usage: u32, bits: *mut *mut c_void, section: *mut c_void, offset: u32) -> HBITMAP;
        pub fn SelectObject(dc: HDC, object: HBITMAP) -> HBITMAP;
        pub fn BitBlt(dest: HDC, x: i32, y: i32, width: i32, height: i32, src: HDC, x0: i32, y0: i32, rop: u32) -> i32;
        pub fn DeleteObject(object: HBITMAP) -> i32;
    }

    /// A 32-bit top-down DIB plus the pointer the OS wrote its pixels through.
    pub struct Dib {
        pub bitmap: HBITMAP,
        pub dc: HDC,
        pub bits: *mut c_void,
        pub width: i32,
        pub height: i32,
    }

    impl Dib {
        pub fn new(width: i32, height: i32) -> Option<Dib> {
            let source = unsafe { GetDC(std::ptr::null_mut()) };
            if source.is_null() {
                return None;
            }
            let memory = unsafe { CreateCompatibleDC(source) };
            if memory.is_null() {
                unsafe { ReleaseDC(std::ptr::null_mut(), source) };
                return None;
            }
            let mut info = BitmapInfo {
                size: 40,
                width,
                // Negative height: rows come top-down, so the buffer reads in the order the caller wants.
                height: -height,
                planes: 1,
                bit_count: 32,
                compression: BI_RGB,
                size_image: (width as u32) * (height as u32) * 4,
                x_pels: 0,
                y_pels: 0,
                colors: [RgbQuad { blue: 0, green: 0, red: 0, alpha: 0 }; 4],
            };
            let mut bits: *mut c_void = std::ptr::null_mut();
            let bitmap = unsafe { CreateDIBSection(memory, &mut info, DIB_RGB_COLORS, &mut bits, std::ptr::null_mut(), 0) };
            unsafe { ReleaseDC(std::ptr::null_mut(), source) };
            if bitmap.is_null() || bits.is_null() {
                unsafe { DeleteDC(memory) };
                return None;
            }
            unsafe { SelectObject(memory, bitmap) };
            Some(Dib { bitmap, dc: memory, bits, width, height })
        }

        /// The pixels as RGBA. GDI writes BGRA little-endian, so the two ends swap here.
        pub fn rgba(&self) -> Vec<u8> {
            let len = (self.width as usize) * (self.height as usize) * 4;
            let raw = unsafe { std::slice::from_raw_parts(self.bits as *const u8, len) };
            let mut out = vec![0u8; len];
            // Whole pixels at a time: the channel rule is one swap per pixel, and walking four bytes
            // per iteration instead of four branchy modulo reads keeps a full-desktop capture cheap.
            let whole = len / 4 * 4;
            for index in 0..(whole / 4) {
                let at = index * 4;
                out[at] = raw[at + 2];
                out[at + 1] = raw[at + 1];
                out[at + 2] = raw[at];
                out[at + 3] = raw[at + 3];
            }
            for index in whole..len {
                match index % 4 {
                    0 => out[index] = raw[index + 2],
                    1 => out[index] = raw[index + 1],
                    2 => out[index] = raw[index - 2],
                    _ => out[index] = raw[index],
                }
            }
            out
        }
    }

    impl Drop for Dib {
        fn drop(&mut self) {
            unsafe {
                DeleteObject(self.bitmap);
                DeleteDC(self.dc);
            }
        }
    }

    /// The window's own rectangle in desktop pixels.
    pub fn window_rect(hwnd: HWND) -> Option<(i32, i32, i32, i32)> {
        let mut rect = WinRect { left: 0, top: 0, right: 0, bottom: 0 };
        if unsafe { GetWindowRect(hwnd, &mut rect) } == 0 {
            return None;
        }
        Some((rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top))
    }

    /// Render a window into a DIB. `PW_RENDERFULLCONTENT` is what lets a composited window paint.
    pub fn print_window(hwnd: HWND, width: i32, height: i32) -> Option<Dib> {
        let dib = Dib::new(width, height)?;
        if unsafe { PrintWindow(hwnd, dib.dc, PW_RENDERFULLCONTENT) } == 0 {
            return None;
        }
        Some(dib)
    }

    /// Copy a screen rectangle into a DIB.
    pub fn blit_screen(rect: super::Rect) -> Option<Dib> {
        let source = unsafe { GetDC(std::ptr::null_mut()) };
        if source.is_null() {
            return None;
        }
        // AUDIT-overnight BUG-009: the `?` below used to return while `source` was still held,
        // leaking one screen DC every time the DIB could not be created. The release now runs on
        // both the failure and the success path.
        let dib = match Dib::new(rect.width, rect.height) {
            Some(d) => d,
            None => {
                unsafe { ReleaseDC(std::ptr::null_mut(), source) };
                return None;
            }
        };
        let ok = unsafe { BitBlt(dib.dc, 0, 0, rect.width, rect.height, source, rect.x, rect.y, SRCCOPY) };
        unsafe { ReleaseDC(std::ptr::null_mut(), source) };
        if ok == 0 {
            return None;
        }
        Some(dib)
    }

    /// BitBlt one rectangle out of an already-rendered DIB. This is how a window capture is cropped.
    pub fn blit_from(dib: &Dib, rect: super::Rect) -> Option<Dib> {
        let out = Dib::new(rect.width, rect.height)?;
        if unsafe { BitBlt(out.dc, 0, 0, rect.width, rect.height, dib.dc, rect.x, rect.y, SRCCOPY) } == 0 {
            return None;
        }
        Some(out)
    }

    pub fn hwnd_of(handle: u64) -> HWND {
        handle as *mut c_void
    }
}

/// Capture a screen rectangle. The rectangle is clamped to what the desktop can hold before any
/// memory is asked for: an unclamped one would size a GDI buffer straight from the request. Off
/// Windows, or when GDI refuses, this is an error rather than an empty image: a blank capture would
/// answer a Pixel-Assert with black.
pub fn capture_screen(rect: Rect) -> Result<Shot, String> {
    #[cfg(windows)]
    {
        if rect.width < 1 || rect.height < 1 {
            return Err("a capture has to name at least one pixel of width and height".to_string());
        }
        // The physical extent is an upper bound: the painted space a screen DC lives in is never
        // larger than it, so clamping here cannot cut a rectangle that GDI could have read.
        let (extent_w, extent_h, _sx, _sy) = crate::desktop_vision::desktop_geometry();
        let area = rect.normalized(extent_w, extent_h);
        let dib = win::blit_screen(area).ok_or_else(|| "BitBlt of that rectangle failed on this desktop".to_string())?;
        Ok(Shot { width: area.width, height: area.height, origin: (area.x, area.y), rgba: dib.rgba(), source: "bitblt" })
    }
    #[cfg(not(windows))]
    {
        let _ = rect;
        Err("pixel capture is a Windows path; this build has no screen reader".to_string())
    }
}

/// Capture a window, optionally cropped to a rectangle inside it. The rectangle is relative to the
/// window's own top-left, which is what a layout map reports.
pub fn capture_window(handle: u64, crop: Option<Rect>) -> Result<Shot, String> {
    #[cfg(windows)]
    {
        let hwnd = win::hwnd_of(handle);
        let (left, top, width, height) = win::window_rect(hwnd).ok_or_else(|| "that window has no rectangle on this desktop".to_string())?;
        let dib = win::print_window(hwnd, width, height).ok_or_else(|| "PrintWindow(PW_RENDERFULLCONTENT) failed for that window".to_string())?;
        match crop {
            Some(rect) => {
                let cropped = rect.normalized(width, height);
                let part = win::blit_from(&dib, cropped).ok_or_else(|| "cropping the window capture failed".to_string())?;
                Ok(Shot { width: cropped.width, height: cropped.height, origin: (left + cropped.x, top + cropped.y), rgba: part.rgba(), source: "printwindow-crop" })
            }
            None => Ok(Shot { width, height, origin: (left, top), rgba: dib.rgba(), source: "printwindow" }),
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (handle, crop);
        Err("window capture is a Windows path; this build has no window reader".to_string())
    }
}

/// Crop an already-captured shot. Kept separate so a Pixel-Assert can read the same shot the crop
/// came from without a second capture. AUDIT2-013: the crop a request asks for is taken out of the
/// DIB before it becomes a shot (`win::blit_from`), so this reader-side helper is reached only by the
/// test that proves the mapping, and it is built for that test alone.
#[cfg(test)]
pub fn crop(shot: &Shot, rect: Rect) -> Shot {
    let rect = rect.normalized(shot.width, shot.height);
    let mut rgba = vec![0u8; (rect.width as usize) * (rect.height as usize) * 4];
    for row in 0..rect.height as usize {
        for column in 0..rect.width as usize {
            let from = ((rect.y as usize + row) * shot.width as usize + rect.x as usize + column) * 4;
            let to = (row * rect.width as usize + column) * 4;
            if let Some(pixel) = shot.rgba.get(from..from + 4) {
                rgba[to..to + 4].copy_from_slice(pixel);
            }
        }
    }
    Shot { width: rect.width, height: rect.height, origin: (shot.origin.0 + rect.x, shot.origin.1 + rect.y), rgba, source: shot.source }
}

/// CRC-32 as the PNG spec defines it, built here so the encoder needs no crate. The implementation
/// lives in `units`, which the ZIP checksum in the archive tests also reads, so both checksums are
/// produced by one routine.
pub use crate::units::crc32;

/// One PNG chunk: length, four-letter type, payload, CRC over type+payload.
fn chunk(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + payload.len());
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    out.extend_from_slice(&crc32(&[kind, payload].concat()).to_be_bytes());
    out
}

/// RGBA to a valid PNG: 8-bit truecolour, no interlace, one filter byte (0 = None) per scanline,
/// zlib-compressed scanlines in `IDAT`.
pub fn png_rgba(width: i32, height: i32, rgba: &[u8]) -> Vec<u8> {
    let width = width.max(0) as u32;
    let height = height.max(0) as u32;
    let mut raw = Vec::with_capacity((width as usize * height as usize * 4) + height as usize);
    for row in 0..height as usize {
        raw.push(0);
        let from = row * width as usize * 4;
        if let Some(line) = rgba.get(from..from + width as usize * 4) {
            raw.extend_from_slice(line);
        } else {
            // A buffer shorter than the geometry names still has to fill the row: a PNG that declares
            // 120 rows and carries 30 of them is rejected by every decoder, not read partially.
            raw.resize(raw.len() + width as usize * 4, 0u8);
        }
    }
    use std::io::Write;
    let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    if encoder.write_all(&raw).is_err() {
        // A compression failure still produces a PNG the decoder can read: store the scanlines
        // uncompressed rather than emitting a truncated file.
        return png_rgba_stored(width, height, &raw);
    }
    let compressed: Vec<u8> = match encoder.finish() {
        Ok(done) => done,
        // A stream that failed to finish is not a truncated IDAT: fall back to stored blocks so the
        // PNG still decodes.
        Err(_) => return png_rgba_stored(width, height, &raw),
    };
    if compressed.is_empty() && !raw.is_empty() {
        return png_rgba_stored(width, height, &raw);
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut header = Vec::with_capacity(13);
    header.extend_from_slice(&width.to_be_bytes());
    header.extend_from_slice(&height.to_be_bytes());
    header.extend_from_slice(&[8, 6, 0, 0, 0]); // bit depth 8, colour type 6 (RGBA), no interlace
    out.extend(chunk(b"IHDR", &header));
    out.extend(chunk(b"IDAT", &compressed));
    out.extend(chunk(b"IEND", b""));
    out
}

/// The fallback path: an `IDAT` written as stored deflate blocks, which a PNG decoder accepts.
fn png_rgba_stored(width: u32, height: u32, raw: &[u8]) -> Vec<u8> {
    // A stored deflate block is a header byte (block type 00 plus the continuation bit), the block
    // length and that length's one's complement, then the bytes themselves; an empty input still needs
    // one final empty block. The zlib wrapper closes with an Adler-32 of the uncompressed data, without
    // which every PNG decoder rejects the IDAT.
    let mut stored = Vec::with_capacity(raw.len() + 10);
    stored.push(0x78);
    stored.push(0x01);
    let blocks = if raw.is_empty() { 1 } else { (raw.len() + 65_534) / 65_535 };
    for position in 0..blocks {
        let start = position * 65_535;
        let finish = (start + 65_535).min(raw.len());
        let part = &raw[start..finish];
        stored.push(if position + 1 == blocks { 0x01 } else { 0x00 });
        let length = part.len() as u16;
        stored.extend_from_slice(&length.to_le_bytes());
        stored.extend_from_slice(&(!length).to_le_bytes());
        stored.extend_from_slice(part);
    }
    let mut adler_a = 1u32;
    let mut adler_b = 0u32;
    for byte in raw {
        adler_a = (adler_a + *byte as u32) % 65_521;
        adler_b = (adler_b + adler_a) % 65_521;
    }
    stored.extend_from_slice(&(((adler_b << 16) | adler_a)).to_be_bytes());
    let mut out = Vec::new();
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut header = Vec::with_capacity(13);
    header.extend_from_slice(&width.to_be_bytes());
    header.extend_from_slice(&height.to_be_bytes());
    header.extend_from_slice(&[8, 6, 0, 0, 0]);
    out.extend(chunk(b"IHDR", &header));
    out.extend(chunk(b"IDAT", &stored));
    out.extend(chunk(b"IEND", b""));
    out
}

/// Base64 without a crate: the standard alphabet, padded. A PNG reaches the model as text.
pub fn base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for part in bytes.chunks(3) {
        let a = part[0] as usize;
        let b = *part.get(1).unwrap_or(&0) as usize;
        let c = *part.get(2).unwrap_or(&0) as usize;
        let packed = (a << 16) | (b << 8) | c;
        out.push(TABLE[(packed >> 18) & 63] as char);
        out.push(TABLE[(packed >> 12) & 63] as char);
        if part.len() > 1 {
            out.push(TABLE[(packed >> 6) & 63] as char);
        } else {
            out.push('=');
        }
        if part.len() > 2 {
            out.push(TABLE[packed & 63] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// How much of a rectangle changed since the previous capture of the same rectangle, as a percent.
/// A pixel counts as changed when any channel moves by more than `tolerance`.
pub fn diff_percent(previous: &[u8], current: &[u8], tolerance: i32) -> f64 {
    let pixels = previous.len() / 4;
    if pixels == 0 || previous.len() != current.len() {
        return 100.0;
    }
    let mut changed = 0usize;
    for index in 0..pixels {
        let at = index * 4;
        let moved = (previous[at] as i32 - current[at] as i32).abs() > tolerance
            || (previous[at + 1] as i32 - current[at + 1] as i32).abs() > tolerance
            || (previous[at + 2] as i32 - current[at + 2] as i32).abs() > tolerance;
        if moved {
            changed += 1;
        }
    }
    (changed as f64 / pixels as f64) * 100.0
}

/// The median colour of the odd square around a point. A median over 3x3 or 5x5 is what a
/// Pixel-Assert compares against, because a single pixel can be an antialiased edge or a stray dot.
pub fn median_colour(shot: &Shot, x: i32, y: i32, radius: i32) -> Option<[u8; 3]> {
    let radius = radius.clamp(1, 4);
    let mut reds = Vec::new();
    let mut greens = Vec::new();
    let mut blues = Vec::new();
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            if let Some(pixel) = shot.pixel(x + dx, y + dy) {
                reds.push(pixel[0]);
                greens.push(pixel[1]);
                blues.push(pixel[2]);
            }
        }
    }
    if reds.is_empty() {
        return None;
    }
    let median = |values: &mut Vec<u8>| {
        values.sort_unstable();
        values[values.len() / 2]
    };
    Some([median(&mut reds), median(&mut greens), median(&mut blues)])
}

/// Relative luminance of an sRGB colour, 0..1. The thresholds a contrast check needs are on this
/// scale, so the answer the vision layer returns is the same scale the layout map flags on.
pub fn relative_luminance(rgb: [u8; 3]) -> f64 {
    let linear = |value: u8| {
        let v = value as f64 / 255.0;
        if v <= 0.03928 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * linear(rgb[0]) + 0.7152 * linear(rgb[1]) + 0.0722 * linear(rgb[2])
}

/// The snapshot ledger: the previous capture of each rectangle, so a Pixel-Diff compares against the
/// same rectangle rather than against whatever happened to be on screen last time. Bounded so a long
/// session cannot grow it without limit.
const SNAPSHOT_KEEP: usize = 24;

pub struct Snapshots {
    held: std::sync::Mutex<Ledger>,
}

/// The ledger behind the mutex: every capture is stored with the clock value it arrived at, so an
/// eviction can name the least recently captured rectangle instead of whatever a hash table happens
/// to iterate first.
struct Ledger {
    clock: usize,
    held: std::collections::HashMap<String, (usize, Vec<u8>)>,
}

impl Snapshots {
    pub fn new() -> Snapshots {
        Snapshots { held: std::sync::Mutex::new(Ledger { clock: 0, held: std::collections::HashMap::new() }) }
    }

    /// Compare against the previous capture of this rectangle, then store this one. Returns the
    /// percentage that changed, or `None` on the first capture of the rectangle.
    pub fn compare(&self, rect: &Rect, shot: &Shot, tolerance: i32) -> Option<f64> {
        let key = rect.key();
        let mut ledger = self.held.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        // The stored capture for this rectangle is moved out of the ledger rather than copied: a full-
        // desktop RGBA runs to millions of bytes, and copying it on every compare was the largest single
        // allocation this door makes. It is put back below with the new capture, so nothing is re-read.
        let previous = ledger.held.remove(&key);
        if ledger.held.len() > SNAPSHOT_KEEP && previous.is_none() {
            // The least recently captured rectangle goes; the one being asked about now is re-inserted
            // below, so a caller that keeps using it can never be starved out by this rule.
            let mut oldest_clock = 0usize;
            let mut oldest_key = "".to_string();
            for entry in ledger.held.iter() {
                let clock = entry.1.0;
                if oldest_key.is_empty() || clock < oldest_clock {
                    oldest_clock = clock;
                    oldest_key = entry.0.clone();
                }
            }
            if !oldest_key.is_empty() {
                ledger.held.remove(&oldest_key);
            }
        }
        ledger.clock += 1;
        let stamp = ledger.clock;
        ledger.held.insert(key, (stamp, shot.rgba.clone()));
        previous.map(|(_clock, old)| diff_percent(&old, &shot.rgba, tolerance))
    }
}

impl Default for Snapshots {
    fn default() -> Self {
        Snapshots::new()
    }
}

#[cfg(test)]
mod tests {
    use super::{base64, crc32, median_colour, png_rgba, png_rgba_stored, relative_luminance, crop, diff_percent, capture_screen, Shot, Rect, Snapshots, SNAPSHOT_KEEP};

    /// The PNG must be a real PNG: the signature, an IHDR that says 8-bit RGBA, zlib IDAT and IEND,
    /// with chunk CRCs a decoder can verify.
    #[test]
    fn a_rgba_buffer_encodes_to_a_decodable_png() {
        let width = 4;
        let height = 3;
        let rgba: Vec<u8> = (0..width * height).flat_map(|i| [i as u8, (i * 3) as u8, (i * 7) as u8, 255]).collect();
        let png = png_rgba(width, height, &rgba);
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n", "the signature is the PNG one");
        assert_eq!(&png[12..16], b"IHDR", "IHDR is the first chunk");
        let header_len = u32::from_be_bytes([png[8], png[9], png[10], png[11]]) as usize;
        assert_eq!(header_len, 13, "IHDR carries exactly the ten fields the spec names");
        assert_eq!(png[16..20], [0, 0, 0, 4], "the width is written big-endian");
        assert_eq!(png[20..24], [0, 0, 0, 3], "the height is written big-endian");
        assert_eq!(png[24..29], [8, 6, 0, 0, 0], "8-bit RGBA, no interlace");
        // The IDAT payload must decompress back to the scanlines: one filter byte per row.
        // A chunk is length, type, payload, CRC; the IHDR chunk is 4 + 4 + 13 + 4 = 25 bytes after
        // the 8-byte signature, so IDAT starts at 33 - its length first, its type after it.
        let idat_at = 8 + 4 + 4 + 13 + 4;
        assert_eq!(&png[idat_at + 4..idat_at + 8], b"IDAT", "IDAT follows IHDR");
        let idat_len = u32::from_be_bytes([png[idat_at], png[idat_at + 1], png[idat_at + 2], png[idat_at + 3]]) as usize;
        assert!(idat_len > 0, "IDAT carries the compressed scanlines");
        let payload = &png[idat_at + 8..idat_at + 8 + idat_len];
        // The scanlines are exactly one filter byte per row plus the row's RGBA pixels, so cap the inflate
        // at that exact size and reject anything that would grow past it (the same ceiling pngread.rs uses).
        let expected = (width * height * 4 + height) as usize;
        let mut decoder = flate2::read::ZlibDecoder::new(&payload[..]);
        let mut raw = Vec::new();
        let mut capped = std::io::Read::take(&mut decoder, (expected + 1usize) as u64);
        std::io::Read::read_to_end(&mut capped, &mut raw).expect("the IDAT is zlib data");
        assert_eq!(raw.len(), expected, "each row carries a filter byte");
        assert_eq!(&raw[1..5], &rgba[0..4], "the first pixel is the first pixel of the buffer");
        // The second pixel has three different channel values, so a swapped R and B would show up here.
        assert_eq!(&raw[5..9], &[1, 3, 7, 255], "red is the first byte of a pixel, blue the third");
        // IEND is the empty chunk the spec defines, with its own CRC.
        assert_eq!(&png[png.len() - 8..], &[0, 0, 0, 0, b'I', b'E', b'N', b'D', 0xAE, 0x42, 0x60, 0x82][4..], "IEND ends the file");
    }

    #[test]
    fn the_crc_is_the_one_the_png_spec_defines() {
        assert_eq!(crc32(b""), 0);
        assert_eq!(crc32(b"IEND"), 0xAE_42_60_82, "the CRC the spec publishes for the empty IEND chunk");
        assert_eq!(crc32(b"abc"), 0x35_24_41_C2);
        assert_eq!(crc32(b"IHDR"), 0xA8_A1_AE_0A);
    }

    #[test]
    fn base64_pads_the_way_a_decoder_reads_it() {
        assert_eq!(base64(b"a"), "YQ==");
        assert_eq!(base64(b"ab"), "YWI=");
        assert_eq!(base64(b"abc"), "YWJj");
        assert_eq!(base64(&[0u8; 6]), "AAAAAAAA", "six bytes need no padding");
    }

    #[test]
    fn a_pixel_assert_reads_the_median_of_the_square_around_the_point() {
        // A 3x3 field whose centre is a stray bright dot: the median is the field, not the dot.
        let mut rgba = vec![0u8; 5 * 5 * 4];
        for index in 0..25 {
            rgba[index * 4] = 40;
            rgba[index * 4 + 1] = 80;
            rgba[index * 4 + 2] = 120;
            rgba[index * 4 + 3] = 255;
        }
        let centre = (2 * 5 + 2) * 4;
        rgba[centre] = 255;
        rgba[centre + 1] = 255;
        rgba[centre + 2] = 255;
        let shot = Shot { width: 5, height: 5, origin: (0, 0), rgba, source: "test" };
        assert_eq!(median_colour(&shot, 2, 2, 1), Some([40, 80, 120]), "a single bright pixel does not win the median");
        assert_eq!(median_colour(&shot, 0, 0, 4), Some([40, 80, 120]), "a radius that runs off the edge still answers");
        assert_eq!(median_colour(&shot, 9, 9, 1), None, "a point outside the shot answers nothing");
        let luma = relative_luminance([40, 80, 120]);
        assert!(luma > 0.02 && luma < 0.20, "a mid-dark colour is a low luminance: {luma}");
        assert!((relative_luminance([255, 255, 255]) - 1.0).abs() < 1e-9, "white is 1.0");
        assert_eq!(relative_luminance([0, 0, 0]), 0.0, "black is 0.0");
    }

    #[test]
    fn a_crop_keeps_the_pixels_the_rectangle_names() {
        let mut rgba = vec![0u8; 8 * 4 * 4];
        for row in 0..4 {
            for column in 0..8 {
                let at = (row * 8 + column) * 4;
                rgba[at] = column as u8;
                rgba[at + 1] = row as u8;
                rgba[at + 2] = 7;
                rgba[at + 3] = 255;
            }
        }
        let shot = Shot { width: 8, height: 4, origin: (0, 0), rgba, source: "test" };
        let cropped = crop(&shot, Rect { x: 3, y: 1, width: 2, height: 2 });
        assert_eq!(cropped.width, 2);
        assert_eq!(cropped.height, 2);
        assert_eq!(&cropped.rgba[0..4], &[3, 1, 7, 255], "the crop starts where the rectangle starts");
        assert_eq!(cropped.origin, (3, 1), "the crop carries the desktop position it was cut from");
        // A desktop coordinate on a cropped shot must read the pixel that coordinate names, not the
        // one at the same offset inside the crop.
        assert_eq!(cropped.pixel_at_screen(3, 1), Some([3, 1, 7, 255]), "a screen coordinate maps into the crop");
        assert_eq!(cropped.pixel_at_screen(4, 2), Some([4, 2, 7, 255]), "the next pixel inside the crop is the next desktop pixel");
        assert_eq!(cropped.pixel_at_screen(0, 0), None, "a coordinate outside the crop answers nothing");
        let clamped = crop(&shot, Rect { x: 6, y: 3, width: 99, height: 99 });
        assert_eq!((clamped.width, clamped.height), (2, 1), "a rectangle wider than the shot is clamped");
    }

    #[test]
    fn the_snapshot_ledger_compares_a_rectangle_against_its_own_previous_capture() {
        let snapshots = Snapshots::new();
        let rect = Rect { x: 10, y: 20, width: 2, height: 2 };
        let first = Shot { width: 2, height: 2, origin: (10, 20), rgba: vec![10; 16], source: "test" };
        assert_eq!(snapshots.compare(&rect, &first, 2), None, "the first capture of a rectangle has nothing to compare against");
        let same = Shot { width: 2, height: 2, origin: (10, 20), rgba: vec![10; 16], source: "test" };
        assert_eq!(snapshots.compare(&rect, &same, 2), Some(0.0), "an unchanged rectangle reports no change");
        let moved = Shot { width: 2, height: 2, origin: (10, 20), rgba: vec![60; 16], source: "test" };
        assert_eq!(snapshots.compare(&rect, &moved, 2), Some(100.0), "every pixel moved past the tolerance");
        // A different rectangle never borrows the previous capture of this one.
        let other = Rect { x: 40, y: 20, width: 2, height: 2 };
        assert_eq!(snapshots.compare(&other, &first, 2), None, "another rectangle starts fresh");
        assert_eq!(diff_percent(&vec![10; 16], &vec![12; 16], 2), 0.0, "a change inside the tolerance is not a change");
    }

    #[test]
    fn the_fallback_idat_is_a_zlib_stream_the_decoder_accepts() {
        // The fallback path has to be exercised directly: it only runs when flate2 fails, which no
        // ordinary buffer triggers. A stored IDAT that a decoder rejects would black out every capture.
        let width = 4;
        let height = 2;
        let raw: Vec<u8> = (0..(width * height * 4 + height)).map(|value| (value * 11) as u8).collect();
        let png = png_rgba_stored(width, height, &raw);
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n", "the fallback writes the same signature");
        assert_eq!(u32::from_be_bytes([png[8], png[9], png[10], png[11]]), 13, "IHDR is still thirteen bytes");
        let idat_at = 8 + 4 + 4 + 13 + 4;
        assert_eq!(&png[idat_at + 4..idat_at + 8], b"IDAT", "the fallback IDAT sits where the compressed one does");
        let idat_len = u32::from_be_bytes([png[idat_at], png[idat_at + 1], png[idat_at + 2], png[idat_at + 3]]) as usize;
        assert!(idat_len > 0, "the fallback IDAT is not empty");
        let payload = &png[idat_at + 8..idat_at + 8 + idat_len];
        assert_eq!(&payload[..2], [0x78, 0x01], "a zlib stream opens with the header that says deflate, no preset dictionary");
        // The block header byte carries the last-block flag in its first bit; this payload fits one block.
        assert_eq!(payload[2], 0x01, "the single stored block is flagged as the last one");
        let mut decoder = flate2::read::ZlibDecoder::new(&payload[..]);
        let mut back = Vec::new();
        std::io::Read::read_to_end(&mut decoder, &mut back).expect("a stored IDAT is zlib data");
        assert_eq!(back, raw, "the stored blocks decompress back to the scanlines they carry");
    }

    #[test]
    fn a_short_buffer_still_fills_the_geometry_it_declares() {
        // The geometry says five rows; the buffer only has two of them. A PNG that declares more rows
        // than it carries is rejected outright, so the missing ones have to be padded here.
        let width = 3;
        let height = 5;
        let rgba: Vec<u8> = vec![9u8; (width as usize) * 2 * 4];
        let png = png_rgba(width, height, &rgba);
        assert_eq!(&png[16..20], [0, 0, 0, 3], "the header declares the width the rows were padded to");
        assert_eq!(&png[20..24], [0, 0, 0, 5], "and the height the buffer fell short of");
        let idat_at = 8 + 4 + 4 + 13 + 4;
        assert_eq!(&png[idat_at + 4..idat_at + 8], b"IDAT", "IDAT follows IHDR");
        let idat_len = u32::from_be_bytes([png[idat_at], png[idat_at + 1], png[idat_at + 2], png[idat_at + 3]]) as usize;
        assert!(idat_len > 0, "the IDAT carries the padded scanlines");
        let payload = &png[idat_at + 8..idat_at + 8 + idat_len];
        let mut decoder = flate2::read::ZlibDecoder::new(&payload[..]);
        let mut raw = Vec::new();
        std::io::Read::read_to_end(&mut decoder, &mut raw).expect("the IDAT is zlib data");
        assert_eq!(raw.len(), (width as usize) * (height as usize) * 4 + (height as usize), "every declared row is present");
        // Each row is a filter byte plus width pixels, so the third row's pixels start after two whole rows.
        let third_row = ((width as usize) * 4 + 1) * 2 + 1;
        assert!(raw[third_row..third_row + (width as usize) * 4].iter().all(|byte| *byte == 0), "the rows past the buffer are zero-filled, not missing");
    }

    #[test]
    fn the_ledger_drops_the_least_recently_used_rectangle() {
        let snapshots = Snapshots::new();
        // Walk more rectangles than the ledger keeps while asking about one hot rectangle every step.
        // A hash-table eviction would drop it often enough to make this flaky; a least-recently-used
        // eviction cannot, because it is touched on every pass.
        let hot = Rect { x: 900, y: 0, width: 2, height: 2 };
        for step in 0..(SNAPSHOT_KEEP + 10) {
            let cold = Rect { x: step as i32 * 4, y: 0, width: 2, height: 2 };
            let shot = Shot { width: 2, height: 2, origin: (0, 0), rgba: vec![step as u8; 16], source: "test" };
            snapshots.compare(&cold, &shot, 2);
            snapshots.compare(&hot, &shot, 2);
        }
        let last = Shot { width: 2, height: 2, origin: (0, 0), rgba: vec![1u8; 16], source: "test" };
        assert!(snapshots.compare(&hot, &last, 2).is_some(), "the rectangle asked about throughout the walk kept its previous capture");
    }

    #[test]
    #[cfg(windows)]
    fn a_rectangle_bigger_than_the_desktop_is_clamped_before_it_is_allocated() {
        let (extent_w, extent_h, _sx, _sy) = crate::desktop_vision::desktop_geometry();
        assert!(extent_w > 0 && extent_h > 0, "this desktop has an extent to clamp against");
        let huge = Rect { x: 0, y: 0, width: extent_w * 40, height: extent_h * 40 };
        match capture_screen(huge) {
            Ok(shot) => assert!(shot.width <= extent_w && shot.height <= extent_h, "the capture is clamped to the desktop that exists"),
            Err(reason) => assert!(!reason.is_empty(), "a rectangle off the screen answers honestly instead"),
        }
    }
}
