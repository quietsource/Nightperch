//! Cooperative cancellation of long compiler work by a wall-clock deadline.
//!
//! A deadline is installed for the extent of one [`within`] call on the
//! current thread. Work that can run long calls [`check`] at its natural step
//! boundaries; once the deadline has passed, `check` abandons the whole
//! computation by unwinding to the enclosing `within`, which reports
//! [`Expired`]. Nothing the abandoned computation built escapes: the caller
//! receives only the typed expiry, never a partial result.

use std::cell::Cell;
use std::time::Instant;

/// The deadline of the enclosing [`within`] passed before its work finished.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Expired;

impl std::fmt::Display for Expired {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the work's deadline passed before it finished")
    }
}

impl std::error::Error for Expired {}

thread_local! {
    static DEADLINE: Cell<Option<Instant>> = const { Cell::new(None) };
}

/// Run `work` under `deadline` (or under the enclosing deadline when it is
/// earlier). Returns `Err(Expired)` when a [`check`] inside `work` observed
/// the deadline passed, or when it had passed before `work` began. Any other
/// panic continues to unwind unchanged.
pub fn within<T>(deadline: Option<Instant>, work: impl FnOnce() -> T) -> Result<T, Expired> {
    let enclosing = DEADLINE.with(Cell::get);
    let effective = match (enclosing, deadline) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    if effective.is_some_and(|deadline| Instant::now() >= deadline) {
        return Err(Expired);
    }
    struct Restore(Option<Instant>);
    impl Drop for Restore {
        fn drop(&mut self) {
            DEADLINE.with(|cell| cell.set(self.0));
        }
    }
    DEADLINE.with(|cell| cell.set(effective));
    let _restore = Restore(enclosing);
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)) {
        Ok(value) => Ok(value),
        Err(payload) => match payload.downcast::<Expired>() {
            // An enclosing `within` with this same deadline also observes it
            // passed; one with a later deadline continues its own work.
            Ok(_) => Err(Expired),
            Err(payload) => std::panic::resume_unwind(payload),
        },
    }
}

/// Abandon the enclosing [`within`] when its deadline has passed. Outside any
/// `within`, or before the deadline, this returns immediately.
pub fn check() {
    if DEADLINE
        .with(Cell::get)
        .is_some_and(|deadline| Instant::now() >= deadline)
    {
        // `resume_unwind` does not run the panic hook: expiry is not a defect
        // and prints nothing.
        std::panic::resume_unwind(Box::new(Expired));
    }
}
