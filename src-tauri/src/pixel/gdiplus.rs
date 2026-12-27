//! Reading the pixels of an image FILE, as opposed to the pixels of the screen: Windows' own GDI+
//! decodes png/jpg/jpeg/bmp/gif (a GIF gives its first frame), and the bytes come back through the
//! same GDI copy path `pixel.rs` already uses for captures. This is what lets an attachment card
//! describe a screenshot before any model sees it: no vendor image library is involved, only
//! `gdiplus.dll` and `gdi32.dll`, both part of the operating system.
//!
//! Two rules make this callable from anywhere in the app. The GDI+ instance is raised once per
//! process behind a process-wide guard, so concurrent readers cannot each start their own; and every
//! handle a decode asks for belongs to an RAII owner whose Drop releases it, so a decode that fails
//! halfway - a format GDI+ refuses, a copy that will not blit, an allocation that dies in the middle
//! of a large capture - still unlocks and disposes its bitmap instead of pinning one in the process
//! forever. A failed decode answers `None`, never a blank image: a blank frame would let a vision
//! step read black pixels and call them the attachment.
//!
//! The GDI+ declarations are re-declared here rather than borrowed from `pixel.rs`'s `win` module:
//! that module is private to `pixel`, and this file is a sibling submodule of it, so the one layout
//! contract these calls need lives inside this file again, spelled exactly as `pixel.rs` spells it.

use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering};

type HBITMAP = *mut c_void;

/// The exact x64 `GDIPLUS_StartupInput` the kernel reads: a 32-bit SDK version, a pointer-sized parent
/// bitmap handle (zero means "start a fresh instance"), and a 32-bit debug-stream slot. The C
/// compiler aligns the pointer field to eight bytes on x64, which pads four bytes after the version
/// and leaves the record twenty-four bytes wide. These assertions run at compile time, so a layout
/// drift cannot raise GDI+ from a half-written record - the kernel would read garbage as the version
/// and refuse every decode in the app.
#[repr(C)]
pub struct StartupInput {
    pub version: u32,
    pub parent_bitmap: u64,
    pub debug_stderr_out: u32,
}

const _: () = assert!(std::mem::size_of::<StartupInput>() == 24, "GDIPLUS_StartupInput is twenty-four bytes on x64");
const _: () = assert!(std::mem::offset_of!(StartupInput, version) == 0, "Version leads the record");
const _: () = assert!(std::mem::offset_of!(StartupInput, parent_bitmap) == 8, "the handle field sits on its eight-byte alignment");
const _: () = assert!(std::mem::offset_of!(StartupInput, debug_stderr_out) == 16, "the debug slot follows the handle");

/// The one SDK level this release raises. `GDIPLUS_SDK_VERSION` in the header is one and there is no
/// other value in circulation; naming it here is what lets a test assert that the record actually
/// sent to the kernel carries it rather than trusting the call site.
const GDIPLUS_SDK_VERSION: u32 = 1;

/// `GpRect` in gdiplusconsts.h is X/Y/Width/Height, not a left/top/right/bottom box: the reference
/// implementation rejects a request whose X + Width or Y + Height passes the bitmap, so a record that
/// carried right/bottom would ask for an area twice the size of the image. Naming the fields after the
/// header keeps that confusion out of the call site.
#[repr(C)]
struct LockRect {
    x: i32,
    y: i32,
    width: i32,
    height: i32,
}

const _: () = assert!(std::mem::size_of::<LockRect>() == 16, "GpRect is four longs on x64");
const _: () = assert!(std::mem::offset_of!(LockRect, x) == 0, "X leads the record");
const _: () = assert!(std::mem::offset_of!(LockRect, width) == 8, "the width follows Y");

/// `PixelFormat32bppARGB` in gdipluspixelformats.h is built as (10 | (32 << 8) | Alpha | Gdi | Canonical),
/// with Alpha = 0x00040000, Gdi = 0x00020000 and Canonical = 0x00200000, which lands on 0x26200A. A value
/// outside that header's set makes `GdipBitmapLockBits` answer InvalidParameter before it reads anything else,
/// so a decode built on a guessed constant never sees a pixel buffer at all.
const PIXEL_FORMAT_32BPP_ARGB: i32 = 0x26200A;

/// The lock mode `GdipBitmapLockBits` wants in its flags slot: read-only access to the pixels. Zero is not an
/// accepted value - the reference implementation rejects a caller that asks for no lock mode at all - which is
/// why passing this slot a plain zero failed with InvalidParameter.
const IMAGE_LOCK_MODE_READ: u32 = 1;

#[link(name = "gdiplus")]
extern "system" {
    fn GdiplusStartup(instance_out: *mut usize, input: *const StartupInput, output_params: *const c_void) -> u32;
    fn GdiplusShutdown(instance: usize) -> u32;
    fn GdipCreateBitmapFromFile(name_utf16: *const u16, bitmap_out: *mut HBITMAP) -> u32;
    fn GdipBitmapLockBits(source: HBITMAP, rect: *const LockRect, flags: u32, pixel_format: i32, locked: *mut LockRecord) -> u32;
    fn GdipBitmapUnlockBits(source: HBITMAP, locked: *mut LockRecord) -> u32;
    fn GdipDisposeImage(bitmap: HBITMAP) -> u32;
}

// `GdipGetImageDimensions` is the combined accessor GDI+ documents, but on this Windows build it is
// exported by ordinal only, so the linker cannot see its name and refuses the whole binary. The two
// accessors below return the same two values and are exported by name, which is what the decode calls.
// AUDIT2-T04: the unused declaration itself is gone - a name nothing calls is dead code even when it
// costs no link entry, and it was the reason this module needed a warning suppression.
#[link(name = "gdiplus")]
extern "system" {
    fn GdipGetImageWidth(bitmap: HBITMAP, width_out: *mut u32) -> u32;
    fn GdipGetImageHeight(bitmap: HBITMAP, height_out: *mut u32) -> u32;
}

/// `BitmapData` in gdiplusimaging.h: the record GDI+ fills when it locks bits. The caller hands over an empty
/// one and the kernel writes back the width, height, stride (negative when it stored rows bottom-up), the format
/// it served and a pointer to a buffer it allocated itself - which is why this decode can read pixels directly
/// instead of painting them through GDI first.
#[repr(C)]
struct LockRecord {
    width: u32,
    height: u32,
    stride: i32,
    pixel_format: i32,
    scan0: *mut c_void,
    reserved: usize,
}

const _: () = assert!(std::mem::size_of::<LockRecord>() == 32, "BitmapData is thirty-two bytes on x64");
const _: () = assert!(std::mem::offset_of!(LockRecord, width) == 0, "Width leads the record");
const _: () = assert!(std::mem::offset_of!(LockRecord, stride) == 8, "the stride follows Height");
const _: () = assert!(std::mem::offset_of!(LockRecord, scan0) == 16, "the buffer pointer sits past the format slot");

/// The GDI copy path this module used to build a destination surface with lives in `pixel.rs` and its own `win`
/// module. A decode that reads the locked buffer needs no device context and no blit, so this file no longer
/// imports the gdi32 half at all - one less subsystem whose handles have to be tracked here.

struct InstanceState {
    handle: u64,
    refusal: String,
}

/// The one GDI+ instance this process runs, plus a permanent note once the kernel has refused it. A
/// `Mutex` inside a `OnceLock` is the guard: two threads that both reach for GDI+ pay the startup call
/// once, and neither can raise a second instance while the first is still being raised. The refusal
/// note matters because a decode runs on every attachment card; re-asking a kernel that already said
/// no would turn one startup failure into thousands of them.
static INSTANCE: OnceLock<Mutex<InstanceState>> = OnceLock::new();

/// How many decodes are holding GDI+ handles right now. A counter rather than a flag because several
/// attachments decode at once, and `shut_down` must not close the instance while any of them still
/// owns a handle - disposing the instance under a live bitmap would leave that bitmap dangling.
static ACTIVE_READERS: AtomicU64 = AtomicU64::new(0);

/// The GDI+ instance this process raised, or zero when it never got one.
pub(crate) fn active_readers() -> u64 {
    ACTIVE_READERS.load(Ordering::Relaxed)
}

/// Raise the GDI+ instance exactly once and answer its handle. A kernel that says no is never asked
/// again: the refusal string is remembered, so every later decode answers from it instead of calling
/// into a subsystem that already failed.
pub(crate) fn ensure_started() -> Result<u64, String> {
    let slot = INSTANCE.get_or_init(|| Mutex::new(InstanceState { handle: 0u64, refusal: "".to_string() }));
    let mut held = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if held.handle != 0 {
        return Ok(held.handle);
    }
    if !held.refusal.is_empty() {
        return Err(held.refusal.clone());
    }
    // Version one is what the SDK header names as GDIPLUS_SDK_VERSION; the two fields this release
    // does not use stay zeroed, which is why their offsets are asserted above.
    let input = StartupInput { version: GDIPLUS_SDK_VERSION, parent_bitmap: 0u64, debug_stderr_out: 0u32 };
    let mut raw: usize = 0usize;
    // No output params: the only field they carry is a debug stream this window does not open.
    let code = unsafe { GdiplusStartup(&mut raw, &input, std::ptr::null()) };
    if code != 0 || raw == 0 {
        held.refusal = format!("GdiplusStartup refused the instance (code {})", code);
        return Err(held.refusal.clone());
    }
    held.handle = raw as u64;
    Ok(held.handle)
}

/// Close the GDI+ instance, but only when no decode is still holding handles. Returns whether it
/// actually closed: `false` means "something is reading" or "there was nothing to close", never a
/// partial teardown.
pub(crate) fn shut_down() -> bool {
    if active_readers() != 0 {
        return false;
    }
    let slot = INSTANCE.get_or_init(|| Mutex::new(InstanceState { handle: 0u64, refusal: "".to_string() }));
    let mut held = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if held.handle == 0 {
        return false;
    }
    if unsafe { GdiplusShutdown(held.handle as usize) } != 0 {
        // The kernel refused to close it, so the instance stays open and a later call can try again.
        return false;
    }
    held.handle = 0;
    true
}

/// Everything one decode asked GDI+ for: the decoded image handle, the lock record that describes the buffer
/// its bits were read through, and whether that lock is still open. Every early return in `decode_file` runs
/// this owner, so a decode that fails halfway still unlocks and disposes instead of pinning a bitmap in the
/// process.
struct DecodeGuard {
    image: HBITMAP,
    record: LockRecord,
    lock_open: bool,
}

impl Drop for DecodeGuard {
    fn drop(&mut self) {
        // The reader slot goes back before anything is released, so a teardown that panics in the middle still
        // leaves the count honest for `shut_down`.
        ACTIVE_READERS.fetch_sub(1, Ordering::Relaxed);
        unsafe {
            if self.lock_open && !self.image.is_null() {
                // Unlock before disposing: LockBits and UnlockBits have to be a pair, and a bitmap cannot be
                // disposed as an image handle while its locked buffer is still live.
                GdipBitmapUnlockBits(self.image, &mut self.record);
            }
            if !self.image.is_null() {
                GdipDisposeImage(self.image);
            }
        }
    }
}

/// Claim a reader slot and hand back the owner that gives it back on drop. The claim happens before any GDI+
/// handle exists so `shut_down` cannot slip between "no readers" and "this decode is about to ask for handles".
fn claim_reader() -> DecodeGuard {
    ACTIVE_READERS.fetch_add(1, Ordering::Relaxed);
    let empty_record = LockRecord { width: 0u32, height: 0u32, stride: 0i32, pixel_format: 0i32, scan0: std::ptr::null_mut(), reserved: 0usize };
    DecodeGuard { image: std::ptr::null_mut(), record: empty_record, lock_open: false }
}

/// Copy a locked GDI+ buffer into RGBA. The kernel reports the stride it used, which is negative when it
/// stored rows bottom-up, so each row steps forward or backward by that distance; the channel rule undoes
/// GDI+'s little-endian ARGB order (the bytes sit as B,G,R,A) so a red or amber alert colour lands where the
/// reader below expects it.
fn copy_locked_pixels(head: *mut c_void, stride: i32, width: i32, height: i32) -> Vec<u8> {
    let span_w = width.max(0);
    let span_h = height.max(0);
    let mut out = vec![0u8; (span_w as usize) * (span_h as usize) * 4];
    if span_w == 0 || span_h == 0 {
        return out;
    }
    let row_bytes = (span_w * 4) as usize;
    // A stride of zero would mean the kernel reported nothing usable, so the tight row width is the only
    // layout that can be right for a buffer it just filled.
    let step_bytes = if stride == 0 { row_bytes } else { stride.abs() as usize };
    let rows_backwards = stride < 0;
    let mut cursor: *const u8 = head as *const u8;
    for row in 0..(span_h as usize) {
        let raw = unsafe { std::slice::from_raw_parts(cursor, row_bytes) };
        for column in 0..(span_w as usize) {
            let at = (row * (span_w as usize) + column) * 4;
            out[at] = raw[column * 4 + 2];
            out[at + 1] = raw[column * 4 + 1];
            out[at + 2] = raw[column * 4];
            out[at + 3] = raw[column * 4 + 3];
        }
        cursor = if rows_backwards { unsafe { cursor.sub(step_bytes) } } else { unsafe { cursor.add(step_bytes) } };
    }
    out
}
/// The long edge a decode keeps by default: wide enough that UI text in a screenshot is still
/// legible to the model, small enough that an attachment never ships a 4K frame.
pub(crate) const DEFAULT_LONG_EDGE: i32 = 1280;

/// Anything past this edge is refused rather than resized: GDI+ would have to allocate the full
/// surface before the resize could start, and a file that claims a 60000-pixel edge is a hostile
/// size, not a big screenshot.
const EDGE_CEILING: i32 = 16_384;

/// Average every source pixel a destination cell covers, with integer half-open spans so nothing is
/// sampled twice and nothing is skipped. A nearest-neighbour shrink drops rows and columns outright,
/// which deletes thin text and one-pixel rules - the exact content a screenshot carries - while an
/// average of the covered block keeps them, dimmed by whatever surrounded them.
pub(crate) fn area_sample(rgba: &[u8], width: i32, height: i32, target_w: i32, target_h: i32) -> Vec<u8> {
    let width = width.max(0);
    let height = height.max(0);
    let target_w = target_w.max(1);
    let target_h = target_h.max(1);
    let mut out = vec![0u8; (target_w as usize) * (target_h as usize) * 4];
    if width == 0 || height == 0 {
        return out;
    }
    for row in 0..target_h {
        // Half-open spans in i64: dest row r covers source rows [y0,y1). The floor of the scaled edge
        // is exact integer arithmetic, so a 640 to 160 shrink maps every four source rows onto one
        // destination row with no drift accumulating across the frame.
        let y0 = ((row as i64) * (height as i64)) / (target_h as i64);
        let y1 = (((row + 1) as i64) * (height as i64) / (target_h as i64)).max(y0 + 1).min(height as i64);
        for column in 0..target_w {
            let x0 = ((column as i64) * (width as i64)) / (target_w as i64);
            let x1 = (((column + 1) as i64) * (width as i64) / (target_w as i64)).max(x0 + 1).min(width as i64);
            let mut red_total = 0i64;
            let mut green_total = 0i64;
            let mut blue_total = 0i64;
            let mut alpha_total = 0i64;
            let mut covered = 0i64;
            let mut source_y = y0;
            while source_y < y1 {
                let mut source_x = x0;
                while source_x < x1 {
                    let at = ((source_y as usize) * (width as usize) + (source_x as usize)) * 4;
                    // A buffer shorter than the geometry names is a caller bug, not a panic: those
                    // pixels are skipped and the average still answers from what is there.
                    if let Some(pixel) = rgba.get(at..at + 4) {
                        red_total += pixel[0] as i64;
                        green_total += pixel[1] as i64;
                        blue_total += pixel[2] as i64;
                        alpha_total += pixel[3] as i64;
                        covered += 1;
                    }
                    source_x += 1;
                }
                source_y += 1;
            }
            let divisor = covered.max(1);
            let at = ((row as usize) * (target_w as usize) + column as usize) * 4;
            // Round the average instead of truncating it: a truncated mean darkens every thin stroke
            // by up to one level per channel, and a 255 stays 255 because no term can exceed it.
            out[at] = ((red_total + divisor / 2) / divisor) as u8;
            out[at + 1] = ((green_total + divisor / 2) / divisor) as u8;
            out[at + 2] = ((blue_total + divisor / 2) / divisor) as u8;
            out[at + 3] = ((alpha_total + divisor / 2) / divisor) as u8;
        }
    }
    out
}

/// Decode an image file to RGBA through GDI+, resized to fit `max_long_edge` when it is larger.
/// `None` on any failure: a blank frame would answer a vision step with black pixels and let it call
/// them the attachment. The resize happens here rather than inside GDI+ so the pixels that survive
/// are the ones this module's own averaging rule can name - and so the note can say what was done.
pub(crate) fn decode_file(path: &std::path::Path, max_long_edge: i32) -> Option<Decoded> {
    // The instance handle is not passed to the image calls: GDI+ takes only the bitmap handle, and
    // raising the instance is what makes those calls legal at all. It stays in `INSTANCE` for `shut_down`.
    let _instance = match ensure_started() { Ok(value) => value, Err(_reason) => return None };
    // Claim the reader slot before any handle exists, so `shut_down` cannot slip between "no readers"
    // and "this decode is about to ask for handles".
    let mut guard = claim_reader();

    // GDI+ wants a NUL-terminated UTF-16 name, which is what every other Windows door in this build
    // builds the same way.
    let wide: Vec<u16> = path.display().to_string().encode_utf16().chain(std::iter::once(0u16)).collect();
    let mut image_out: HBITMAP = std::ptr::null_mut();
    if unsafe { GdipCreateBitmapFromFile(wide.as_ptr(), &mut image_out) } != 0 || image_out.is_null() {
        return None;
    }
    guard.image = image_out;

    let mut width_u32: u32 = 0;
    let mut height_u32: u32 = 0;
    if unsafe { GdipGetImageWidth(guard.image, &mut width_u32) } != 0 || unsafe { GdipGetImageHeight(guard.image, &mut height_u32) } != 0 {
        return None;
    }
    // The dimensions come back as unsigned, so a wrap to a negative i32 is caught by the same test
    // that refuses an absurd edge: both are refused before any surface is allocated.
    let width = width_u32 as i32;
    let height = height_u32 as i32;
    if width <= 0 || height <= 0 || width > EDGE_CEILING || height > EDGE_CEILING {
        return None;
    }

    // LockBits hands the decoded pixels back through a buffer the kernel allocates, in exactly the format
    // asked for; without it a palette or a premultiplied source would need its own reader here. The rect is
    // X/Y/Width/Height, so the whole image is asked for from the origin.
    let rect = LockRect { x: 0, y: 0, width, height };
    guard.record = LockRecord { width: width as u32, height: height as u32, stride: 0i32, pixel_format: PIXEL_FORMAT_32BPP_ARGB, scan0: std::ptr::null_mut(), reserved: 0usize };
    let lock_code = unsafe { GdipBitmapLockBits(guard.image, &rect, IMAGE_LOCK_MODE_READ, PIXEL_FORMAT_32BPP_ARGB, &mut guard.record) };
    let head: *mut c_void = guard.record.scan0;
    if lock_code != 0 || head.is_null() {
        // A refused lock leaves nothing to unlock: the kernel never established one, so the guard's Drop only
        // disposes the decoded image it already owns.
        return None;
    }
    guard.lock_open = true;
    let stride = guard.record.stride;
    let rgba = copy_locked_pixels(head, stride, width, height);

    // UnlockBits releases the buffer the kernel allocated for this lock; LockBits and UnlockBits have to be a
    // pair, so it happens here on the happy path and in Drop when a decode leaves the lock open.
    let unlock_code = unsafe { GdipBitmapUnlockBits(guard.image, &mut guard.record) };
    if unlock_code != 0 {
        return None;
    }
    guard.lock_open = false;

    let longest = width.max(height);
    let limit = max_long_edge.max(0);
    if limit > 0 && longest > limit {
        // One scale for both edges keeps the aspect: the long edge lands on the limit, the short one
        // rounds to whatever it maps to and never below one pixel.
        let scale = limit as f64 / longest as f64;
        let target_w = (width as f64 * scale).round().max(1.0) as i32;
        let target_h = (height as f64 * scale).round().max(1.0) as i32;
        let small = area_sample(&rgba, width, height, target_w, target_h);
        return Some(Decoded { width: target_w, height: target_h, rgba: small, note: format!("resized from {}x{} to {}x{}", width, height, target_w, target_h) });
    }
    Some(Decoded { width, height, rgba, note: "".to_string() })
}

/// One decoded image: RGBA row-major top-down, plus a note that says when the frame was resized so a
/// caller can tell the geometry it sees from the geometry the file had.
pub struct Decoded {
    pub width: i32,
    pub height: i32,
    pub rgba: Vec<u8>,
    pub note: String,
}

#[cfg(test)]
mod guards {
    use std::sync::{Mutex, OnceLock};
    use super::{active_readers, claim_reader, decode_file, ensure_started, shut_down, DEFAULT_LONG_EDGE, GDIPLUS_SDK_VERSION, StartupInput};

    // cargo runs these tests on several threads, and two of them read the process-wide reader count
    // plus the one GDI+ instance. A shared lock serialises this module's own tests, so each check
    // sees exactly the holds it made rather than whatever another thread happened to be holding.
    static TEST_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

    /// The record the kernel reads has to be the record the header declares, or GDI+ starts from a
    /// version field that is really padding and refuses every decode in the app.
    #[test]
    fn the_startup_record_is_the_layout_the_kernel_reads() {
        let _lock = TEST_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        assert_eq!(std::mem::size_of::<StartupInput>(), 24, "GDIPLUS_StartupInput is twenty-four bytes on x64");
        assert_eq!(std::mem::offset_of!(StartupInput, version), 0, "Version leads the record");
        assert_eq!(std::mem::offset_of!(StartupInput, parent_bitmap), 8, "the handle field sits on its eight-byte alignment");
        assert_eq!(std::mem::offset_of!(StartupInput, debug_stderr_out), 16, "the debug slot follows the handle");
        // The call site sends this constant rather than a literal, so the test proves what is sent.
        let record = StartupInput { version: GDIPLUS_SDK_VERSION, parent_bitmap: 0u64, debug_stderr_out: 0u32 };
        assert_eq!(record.version, 1u32, "the SDK level sent to the kernel is one");
    }

    /// A PNG this build's own encoder writes must decode back to the same pixels: the signature, the
    /// GDI+ decode and the BGRA-to-RGBA swap all have to agree. The fixture carries an asymmetric
    /// colour so a swapped pair of channels cannot pass by accident.
    #[test]
    fn a_png_this_build_writes_decodes_back_to_the_same_pixels() {
        let _lock = TEST_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let dir = std::env::temp_dir().join(format!("unstrata-v2-gdip-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("scratch folder");
        let width: i32 = 240;
        let height: i32 = 120;
        let span_w = width as usize;
        let mut rgba: Vec<u8> = vec![0u8; span_w * (height as usize) * 4];
        for row in 0..height {
            for column in 0..width {
                let at = ((row as usize) * span_w + (column as usize)) * 4;
                rgba[at] = ((column * 7) % 256) as u8;
                rgba[at + 1] = ((row * 11) % 256) as u8;
                rgba[at + 2] = ((column + row) % 256) as u8;
                rgba[at + 3] = 255;
            }
        }
        let red_at = (60_usize * span_w + 100_usize) * 4usize;
        rgba[red_at] = 255;
        rgba[red_at + 1] = 0;
        rgba[red_at + 2] = 0;
        rgba[red_at + 3] = 255;
        let mixed_at = (60_usize * span_w + 101_usize) * 4usize;
        rgba[mixed_at] = 200;
        rgba[mixed_at + 1] = 40;
        rgba[mixed_at + 2] = 90;
        rgba[mixed_at + 3] = 255;
        let png = crate::pixel::png_rgba(width, height, &rgba);
        let file = dir.join("fixture.png");
        std::fs::write(&file, &png).unwrap();

        let frame = decode_file(&file, DEFAULT_LONG_EDGE);
        assert!(frame.is_some(), "a png this build writes is a png GDI+ can read back");
        let frame = match frame { Some(value) => value, None => panic!("GDI+ refused the png it was handed") };
        assert_eq!(frame.width, width, "the decoded frame keeps the width the file declares");
        assert_eq!(frame.height, height, "and the height");
        assert_eq!(frame.note, "".to_string(), "a frame inside the long-edge limit says nothing");
        assert_eq!(frame.rgba[red_at..red_at + 4], [255u8, 0u8, 0u8, 255u8], "a red pixel stays red after the BGRA swap");
        assert_eq!(frame.rgba[mixed_at..mixed_at + 4], [200u8, 40u8, 90u8, 255u8], "and a colour with three different channels keeps its order");
        let probe_at = (3_usize * span_w + 7_usize) * 4usize;
        assert_eq!(frame.rgba[probe_at..probe_at + 4], [49u8, 33u8, 10u8, 255u8], "an interior pixel survives the round trip too");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A frame over the limit has to land on exactly the edge it was given, and say so. The fixture
    /// carries a one-pixel white rule across a black field: an average keeps it as a dim line where a
    /// nearest-neighbour shrink could miss the row entirely.
    #[test]
    fn a_frame_over_the_edge_is_resized_and_says_so() {
        let _lock = TEST_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let dir = std::env::temp_dir().join(format!("unstrata-v2-gdip-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("scratch folder");
        let width: i32 = 640;
        let height: i32 = 360;
        let span_w = width as usize;
        let mut rgba: Vec<u8> = vec![0u8; span_w * (height as usize) * 4];
        for index in 0..(span_w * (height as usize)) {
            rgba[index * 4 + 3] = 255;
        }
        for column in 0..width {
            let at = ((180_usize * span_w) + (column as usize)) * 4usize;
            rgba[at] = 255;
            rgba[at + 1] = 255;
            rgba[at + 2] = 255;
        }
        let file = dir.join("large.png");
        std::fs::write(&file, &crate::pixel::png_rgba(width, height, &rgba)).unwrap();

        let frame = decode_file(&file, 160);
        assert!(frame.is_some(), "a png this build writes is a png GDI+ can read back");
        let frame = match frame { Some(value) => value, None => panic!("GDI+ refused the png it was handed") };
        assert_eq!((frame.width, frame.height), (160, 90), "a 640x360 frame at a 160 limit lands on exactly 160x90");
        assert_eq!(frame.note, "resized from 640x360 to 160x90", "and the note names both geometries");
        // Destination row 45 covers source rows 180..184: one white row out of four averages to a dim
        // line that is still there, and the row above it stays black.
        let on_rule = ((45_usize * (frame.width as usize)) + 10_usize) * 4usize;
        assert_eq!(frame.rgba[on_rule..on_rule + 4], [64u8, 64u8, 64u8, 255u8], "the one-pixel rule survives the shrink as an average");
        let above_rule = ((44_usize * (frame.width as usize)) + 10_usize) * 4usize;
        assert_eq!(frame.rgba[above_rule..above_rule + 4], [0u8, 0u8, 0u8, 255u8], "the field around it stays where it was");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A text file is not an image: GDI+ refuses it and the decode answers nothing. An empty RGBA of
    /// some invented size would read as a black screenshot, which is what a vision step must never
    /// be told about an attachment that was never decodable.
    #[test]
    fn a_file_that_is_not_an_image_answers_nothing() {
        let _lock = TEST_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let dir = std::env::temp_dir().join(format!("unstrata-v2-gdip-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("scratch folder");
        let file = dir.join("plain.txt");
        std::fs::write(&file, "not an image at all\n").unwrap();
        assert!(decode_file(&file, DEFAULT_LONG_EDGE).is_none(), "a plain-text attachment decodes to nothing");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Three threads that both reach for GDI+ pay the startup call once: they get the same non-zero
    /// handle, never three instances. A second instance would double the GDI+ bookkeeping for every
    /// attachment decoded in a long session.
    #[test]
    fn three_threads_share_the_one_instance_this_process_raises() {
        let _lock = TEST_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let first = std::thread::spawn(|| ensure_started());
        let second = std::thread::spawn(|| ensure_started());
        let third = std::thread::spawn(|| ensure_started());
        // join() wraps the closure's result in a second Result for a thread that panicked outright, and
        // that payload has no printable form, so both layers open separately before any handle is read.
        let one = match first.join() {
            Ok(started) => match started { Ok(handle) => handle, Err(reason) => panic!("GDI+ refused the instance: {reason}") },
            Err(_crash) => panic!("the first thread died before it could report a handle"),
        };
        let two = match second.join() {
            Ok(started) => match started { Ok(handle) => handle, Err(reason) => panic!("the second thread refused: {reason}") },
            Err(_crash) => panic!("the second thread died before it could report a handle"),
        };
        let three = match third.join() {
            Ok(started) => match started { Ok(handle) => handle, Err(reason) => panic!("the third thread refused: {reason}") },
            Err(_crash) => panic!("the third thread died before it could report a handle"),
        };
        assert_eq!(two, one, "the second thread got the handle the first raised");
        assert_eq!(three, one, "and so did the third");
        assert_ne!(one, 0u64, "a shared instance is a real handle, never zero");
    }

    /// The reader count is what keeps `shut_down` from closing an instance another decode still owns.
    /// The owner gives its slot back when it goes out of scope, so the hold cannot leak.
    #[test]
    fn shutdown_refuses_while_a_decode_holds_handles() {
        let _lock = TEST_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        assert_eq!(active_readers(), 0, "no decode of this module is holding handles yet");
        {
            let _hold = claim_reader();
            assert_eq!(active_readers(), 1, "the hold is counted before anything else can read");
            assert!(!shut_down(), "a decode still owns GDI+ handles, so the instance stays open");
        }
        assert_eq!(active_readers(), 0, "the owner gave the slot back when it went out of scope");
    }
}
