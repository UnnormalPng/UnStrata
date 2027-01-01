//! The System Monitor's Storage & Disk Speed card.
//!
//! Two doors, both read-only over the kernel and both needing no admin rights:
//!   * `GET /api/disk/drives` - the fixed drives the user can see, with their free space and a
//!     read-only directory-permission check, so a read-only or inaccessible volume never reaches
//!     the benchmark button without creating a probe file.
//!   * `POST /api/disk/benchmark` - an unbuffered sequential read of a temp file on one chosen drive.
//!     It runs only on an explicit click (the UI never calls it on its own), writes a 32 MiB file
//!     with `FILE_FLAG_NO_BUFFERING`, reads it back through a 4096-byte-aligned buffer, and deletes the
//!     temp file on every path out of the function.
//!
//! The read uses `FILE_FLAG_NO_BUFFERING`, which makes the kernel require both the buffer pointer and
//! the transfer size to be multiples of the sector size (4096). The buffer is allocated with
//! `Layout::from_size_align` so `ReadFile` never answers `ERROR_INVALID_PARAMETER` (87).

use std::alloc::{alloc, dealloc, Layout};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use serde_json::Value;

use crate::win_ffi::{
    CloseHandle, CreateFileW, CREATE_NEW, DRIVE_FIXED, FILE_FLAG_NO_BUFFERING, FILE_SHARE_READ,
    FILE_SHARE_WRITE, GENERIC_READ, GENERIC_WRITE, GetDiskFreeSpaceExW, GetDriveTypeW,
    GetLogicalDrives, GetLastError, OPEN_EXISTING, ReadFile, wide, WriteFile,
};

/// The temp file the benchmark writes: 32 MiB, a multiple of the 4096 sector size. Inside the
/// required 32-64 MiB range and quick enough on a slow disk that the button does not feel stuck.
const BENCH_SIZE: u64 = 32 * 1024 * 1024;
/// The read/write buffer: 1 MiB, also a multiple of 4096. Larger than one sector so the syscall
/// overhead is negligible against the disk transfer it measures.
const BUF_SIZE: usize = 1024 * 1024;
/// The alignment both the buffer and every transfer must honor under `FILE_FLAG_NO_BUFFERING`.
const ALIGN: usize = 4096;

/// A counter so two benchmarks started at the same instant never collide on the temp file name.
static NEXT_ID: AtomicU64 = AtomicU64::new(0);

/// The temp file the benchmark leaves behind if it dies mid-way. `Drop` removes it, so a panic or an
/// early return cannot leave a 32 MiB file on the user's disk. The handle is always closed before the
/// guard is dropped, because Windows refuses to delete a file whose handle is still open.
struct TempFileGuard {
    path: String,
    removed: bool,
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if !self.removed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// The kernel's last error as a short string, for the message a refused benchmark returns.
fn win_error() -> String {
    #[cfg(windows)]
    {
        let code = unsafe { GetLastError() };
        format!("kernel error {}", code)
    }
    #[cfg(not(windows))]
    {
        String::from("not available on this platform")
    }
}

/// Test the directory's write permission without creating, writing or deleting anything. Opening an
/// existing directory with FILE_WRITE_DATA | FILE_APPEND_DATA and BACKUP_SEMANTICS performs the
/// Windows access check;
/// it does not prove that every later file creation will succeed, but it keeps the census read-only.
fn is_writable(path: &str) -> bool {
    #[cfg(windows)]
    {
        const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
        const FILE_WRITE_DATA: u32 = 0x0002;
        const FILE_APPEND_DATA: u32 = 0x0004;
        let name = wide(path);
        let handle = unsafe {
            CreateFileW(
                name.as_ptr(),
                FILE_WRITE_DATA | FILE_APPEND_DATA,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                std::ptr::null(),
                OPEN_EXISTING,
                FILE_FLAG_BACKUP_SEMANTICS,
                std::ptr::null_mut(),
            )
        };
        if handle.is_null() || handle == (-1_isize) as *mut std::ffi::c_void {
            return false;
        }
        unsafe { CloseHandle(handle) };
        true
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        false
    }
}

/// The directory a writability probe or benchmark should live in for a drive letter. The drive that
/// holds the OS temp directory is probed and benched inside that temp directory rather than at the
/// drive root: writing to `C:\` needs system privileges, so probing the root would report the C:
/// drive read-only even though it is perfectly writable. Every other drive keeps the old behavior
/// (probe and bench at the drive root). The returned path always ends with a backslash so callers can
/// append a file name directly.
#[cfg(windows)]
fn bench_dir_for(letter: &str) -> String {
    let temp = std::env::temp_dir();
    let temp_letter = temp
        .as_os_str()
        .to_str()
        .and_then(|s| s.chars().next())
        .filter(|&c| c.is_ascii_uppercase());
    if temp_letter == Some(letter.chars().next().unwrap_or('\0')) {
        let mut dir = temp.to_string_lossy().into_owned();
        if !dir.ends_with('\\') {
            dir.push('\\');
        }
        return dir;
    }
    format!("{}:\\", letter)
}

#[cfg(not(windows))]
fn bench_dir_for(letter: &str) -> String {
    format!("{}:\\", letter)
}

/// The fixed drives on this machine, with free space and a writability flag, as the card's table reads.
pub fn list_drives() -> Value {
    #[cfg(windows)]
    {
        let mask = unsafe { GetLogicalDrives() };
        if mask == 0 {
            return serde_json::json!({ "drives": [] });
        }
        let mut drives = Vec::new();
        for i in 0..26u32 {
            if (mask & (1 << i)) == 0 {
                continue;
            }
            let letter = (b'A' + i as u8) as char;
            let path = format!("{}:\\", letter);
            let drive_type = unsafe { GetDriveTypeW(wide(&path).as_ptr()) };
            if drive_type != DRIVE_FIXED {
                continue;
            }
            let mut free: u64 = 0;
            let mut total: u64 = 0;
            let mut avail: u64 = 0;
            let ok = unsafe {
                GetDiskFreeSpaceExW(wide(&path).as_ptr(), &mut free, &mut total, &mut avail) == 1
            };
            drives.push(serde_json::json!({
                "drive": letter.to_string(),
                "total_bytes": if ok { total } else { 0 },
                "free_bytes": if ok { free } else { 0 },
                "used_bytes": if ok { total.saturating_sub(free) } else { 0 },
                "writable": is_writable(&bench_dir_for(&letter.to_string())),
            }));
        }
        serde_json::json!({ "drives": drives })
    }
    #[cfg(not(windows))]
    {
        serde_json::json!({ "drives": [] })
    }
}

/// Run the unbuffered sequential read benchmark on one drive, named by its letter. Returns the measured
/// throughput, or the reason the benchmark was refused. Nothing here is called automatically: the UI
/// posts to this door only when a person presses the button.
pub fn benchmark_drive(letter: &str) -> Result<Value, String> {
    let letter = letter.trim().to_uppercase();
    if letter.len() != 1 || !letter.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
        return Err("drive letter must be a single A-Z character".to_string());
    }
    #[cfg(windows)]
    {
        run_benchmark(&letter)
    }
    #[cfg(not(windows))]
    {
        Err("disk benchmark is only available on Windows".to_string())
    }
}

/// The benchmark body: write a 32 MiB temp file with `FILE_FLAG_NO_BUFFERING`, read it back
/// sequentially through an aligned buffer, measure the throughput, and delete the file.
fn run_benchmark(letter: &str) -> Result<Value, String> {
    // The benchmark file lives in the temp directory when that drive holds it (see `bench_dir_for`),
    // so the C: drive can be benched without needing write access to the `C:\` root.
    let dir = bench_dir_for(letter);
    let path = format!(
        "{}unstrata_disk_bench_{}_{}.tmp",
        dir,
        std::process::id(),
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    );
    let mut guard = TempFileGuard { path: path.clone(), removed: false };

    // --- write phase: unbuffered so the bytes reach the media and the read measures the disk ---
    let layout = Layout::from_size_align(BUF_SIZE, ALIGN).expect("4096-aligned 1 MiB layout");
    let buf = unsafe { alloc(layout) };
    if buf.is_null() {
        return Err("failed to allocate the benchmark buffer".to_string());
    }
    // A non-zero pattern, so the file is not optimized away as an empty page.
    unsafe { std::ptr::write_bytes(buf as *mut u8, 0xAB, BUF_SIZE) };

    let name = wide(&path);
    let write_handle = unsafe {
        CreateFileW(
            name.as_ptr(),
            GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            std::ptr::null(),
            CREATE_NEW,
            FILE_FLAG_NO_BUFFERING,
            std::ptr::null_mut(),
        )
    };
    if write_handle.is_null() {
        unsafe { dealloc(buf, layout) };
        return Err(format!("cannot create the temp file on {}: {}", letter, win_error()));
    }

    let mut written_total: u64 = 0;
    let mut write_ok = true;
    while written_total < BENCH_SIZE {
        let remaining = (BENCH_SIZE - written_total) as usize;
        let chunk = remaining.min(BUF_SIZE);
        let mut written: u32 = 0;
        let r = unsafe {
            WriteFile(write_handle, buf as *const u8, chunk as u32, &mut written, std::ptr::null_mut())
        };
        if r == 0 || written as usize != chunk {
            write_ok = false;
            break;
        }
        written_total += written as u64;
    }
    unsafe { CloseHandle(write_handle) };
    unsafe { dealloc(buf, layout) };
    if !write_ok {
        return Err("the write phase failed".to_string());
    }

    // --- read phase: unbuffered, sequential, timed ---
    let read_handle = unsafe {
        CreateFileW(
            name.as_ptr(),
            GENERIC_READ,
            FILE_SHARE_READ,
            std::ptr::null(),
            OPEN_EXISTING,
            FILE_FLAG_NO_BUFFERING,
            std::ptr::null_mut(),
        )
    };
    if read_handle.is_null() {
        return Err(format!("cannot open the temp file for reading on {}: {}", letter, win_error()));
    }

    let layout = Layout::from_size_align(BUF_SIZE, ALIGN).expect("4096-aligned 1 MiB layout");
    let buf = unsafe { alloc(layout) };
    if buf.is_null() {
        unsafe { CloseHandle(read_handle) };
        return Err("failed to allocate the benchmark buffer".to_string());
    }

    let start = Instant::now();
    let mut read_total: u64 = 0;
    let mut read_ok = true;
    while read_total < BENCH_SIZE {
        let remaining = (BENCH_SIZE - read_total) as usize;
        let chunk = remaining.min(BUF_SIZE);
        let mut read: u32 = 0;
        let r = unsafe {
            ReadFile(read_handle, buf as *mut u8, chunk as u32, &mut read, std::ptr::null_mut())
        };
        if r == 0 || read as usize != chunk {
            read_ok = false;
            break;
        }
        read_total += read as u64;
    }
    let elapsed = start.elapsed();
    unsafe { CloseHandle(read_handle) };
    unsafe { dealloc(buf, layout) };
    if !read_ok {
        return Err("the read phase failed".to_string());
    }

    // Do not report a clean benchmark while leaving its 32 MiB scratch file behind. If deletion is
    // refused, the guard remains armed so Drop can retry instead of silently losing the cleanup.
    match std::fs::remove_file(&path) {
        Ok(()) => guard.removed = true,
        Err(err) => return Err(format!("the benchmark temp file could not be removed: {err}")),
    }

    let elapsed_ms = elapsed.as_millis();
    let read_mibps = if elapsed_ms > 0 {
        (read_total as f64 / (1024.0 * 1024.0)) / (elapsed_ms as f64 / 1000.0)
    } else {
        0.0
    };
    Ok(serde_json::json!({
        "drive": letter,
        "size_bytes": read_total,
        "read_mibps": (read_mibps * 10.0).round() / 10.0,
        "elapsed_ms": elapsed_ms,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn benchmark_letter_is_validated() {
        // A missing or malformed letter is refused before any file is touched, so these never reach the disk.
        assert!(benchmark_drive("").is_err());
        assert!(benchmark_drive("C1").is_err());
        assert!(benchmark_drive("123").is_err());
    }
}
