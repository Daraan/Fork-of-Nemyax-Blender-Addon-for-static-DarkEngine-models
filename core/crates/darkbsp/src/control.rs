//! Watching and stopping a build from another thread: the counted work so far, and a cancel flag
//! that the search looks at once per node. A cancelled build unwinds with `Cancelled`.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

#[derive(Default)]
pub struct Control {
    pub cancel: AtomicBool,
    /// Share of the work limit the search has used, in 1/1000 (0 while greedy runs).
    pub share: AtomicU32,
}

/// Panic payload of a cancelled build.
pub struct Cancelled;

// shortcut: per thread, so the threads of `restarts` do not see it (the add-on never uses that
// strategy); put it in `Env` if they ever have to stop too
thread_local!(static CURRENT: RefCell<Option<Arc<Control>>> = const { RefCell::new(None) });

pub(crate) fn enter(control: Arc<Control>) {
    CURRENT.set(Some(control));
}

/// This thread's `Control`, to hand on to a thread it starts.
pub(crate) fn current() -> Option<Arc<Control>> {
    CURRENT.with_borrow(Clone::clone)
}

/// Ends the build if it was cancelled. `resume_unwind` prints no panic message.
pub(crate) fn check() {
    if CURRENT.with_borrow(|c| c.as_ref().is_some_and(|c| c.cancel.load(Relaxed))) {
        std::panic::resume_unwind(Box::new(Cancelled));
    }
}

pub(crate) fn set_share(done: u64, total: u64) {
    CURRENT.with_borrow(|c| {
        if let Some(c) = c {
            // threads report out of order: the share never runs backwards
            c.share.fetch_max((done.min(total) as u128 * 1000 / total.max(1) as u128) as u32, Relaxed);
        }
    });
}
