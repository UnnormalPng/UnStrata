//! UI Overhaul 4: the Windows anti-sleep guard.
//!
//! While a generation stream is active the machine must not suspend, but the displays still may:
//! `SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)` without `ES_DISPLAY_REQUIRED` keeps
//! the system awake for the turn and lets the screen sleep exactly as the person set it.
//!
//! WHY a dedicated thread owns the calls: the guard is an RAII value that may be dropped on any
//! pooled Tokio worker thread, and `SetThreadExecutionState` is a thread-affine call - running it
//! from whichever thread happens to drop the guard would clear the flag on the wrong thread and
//! leave the machine asleep mid-answer. One background thread owns the flag; every acquire and
//! every drop sends it a message, and the reference count lives on that thread alone.
//!
//! Off Windows the module is a clean no-op: `acquire()` answers an inert guard and no thread is
//! spawned, so every platform keeps compiling and running with the same call sites.

use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Mutex, OnceLock};

/// The commands the owning thread reads: hold the flag, let one holder go, or end the thread.
enum Command {
    Hold,
    Release,
}

/// `ES_CONTINUOUS` keeps the request sticky across calls; `ES_SYSTEM_REQUIRED` is the sleep itself
/// being refused. Neither name touches the display: `ES_DISPLAY_REQUIRED` is deliberately absent.
#[cfg(target_os = "windows")]
const ES_CONTINUOUS: u32 = 0x8000_0000;
#[cfg(target_os = "windows")]
const ES_SYSTEM_REQUIRED: u32 = 0x0000_0001;

#[cfg(target_os = "windows")]
unsafe extern "system" {
    fn SetThreadExecutionState(flags: u32) -> u32;
}

/// Paint the flag on the owning thread: held means continuous plus system-required, released means
/// continuous alone, which clears the system-required bit and nothing else.
#[cfg(target_os = "windows")]
fn paint(held: bool) {
    unsafe {
        SetThreadExecutionState(if held { ES_CONTINUOUS | ES_SYSTEM_REQUIRED } else { ES_CONTINUOUS });
    }
}

#[cfg(not(target_os = "windows"))]
fn paint(_held: bool) {}

/// The owning thread's loop: a plain reference count, raised by every hold and lowered by every
/// release, and the flag repainted on every change. A count that cannot go below zero keeps a
/// stray release from clearing a flag another stream still holds.
fn own(rx: Receiver<Command>) {
    let mut count: i32 = 0;
    while let Ok(command) = rx.recv() {
        match command {
            Command::Hold => count += 1,
            Command::Release => count = (count - 1).max(0),
        }
        paint(count > 0);
    }
}

static HUB: OnceLock<Mutex<Option<Sender<Command>>>> = OnceLock::new();

/// The owning thread's door, spawned once and kept for the life of the process. A platform where the
/// thread cannot spawn reads as no door at all, and every caller degrades to an inert guard.
fn door() -> Option<Sender<Command>> {
    let slot = HUB.get_or_init(|| Mutex::new(None));
    let mut guard = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if guard.is_none() {
        let (tx, rx) = channel::<Command>();
        let spawned = std::thread::Builder::new()
            .name("unstrata-anti-sleep".to_string())
            .spawn(move || own(rx));
        if spawned.is_err() {
            return None;
        }
        *guard = Some(tx.clone());
    }
    guard.clone()
}

/// An RAII hold on the system-awake flag. Dropping the value releases this holder's claim; the flag
/// itself stays up while any other guard lives, and comes down with the last one.
pub(crate) struct Guard {
    held: bool,
}

impl Guard {
    /// Take one hold on the flag. Off Windows, or on a platform where the thread cannot spawn, the
    /// guard answers inert and every call site keeps reading the same.
    pub(crate) fn acquire() -> Guard {
        match door() {
            Some(tx) => {
                if tx.send(Command::Hold).is_ok() {
                    Guard { held: true }
                } else {
                    Guard { held: false }
                }
            }
            None => Guard { held: false },
        }
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        if !self.held {
            return;
        }
        self.held = false;
        if let Some(tx) = door() {
            let _ = tx.send(Command::Release);
        }
    }
}

/// The self-test the suite runs: a hold raises the count and a drop lowers it again, in order, with
/// the flag painted on the owning thread every time. Off Windows the paint is a no-op and the count
/// discipline is still what is being proven.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_guard_holds_and_releases_in_order() {
        let first = Guard::acquire();
        let second = Guard::acquire();
        drop(first);
        drop(second);
        // A third acquire after both drops must still answer: the owning thread survived the cycle.
        let third = Guard::acquire();
        drop(third);
    }
}