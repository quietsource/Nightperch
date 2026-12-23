//! Tokio runtime construction under [`seismic_threads`]'s share, stack, and
//! panic policy.
//!
//! Kept in a separate crate from `seismic-threads` so the process's thread
//! policy (depended on by `seismic-lang`, `seismic-runtime`, `perchcore-kernels`,
//! etc.) never carries a `tokio` dependency whose downstream feature unification
//! would invalidate `perchcore-kernels` across binaries.

#![allow(
    clippy::disallowed_methods,
    reason = "the one place the engine builds a Tokio runtime"
)]

/// A multi-threaded Tokio runtime whose worker count is [`seismic_threads::share`]
/// and whose workers and blocking threads have [`seismic_threads::STACK_BYTES`] of
/// stack: every runtime of the process is built here, so work that blocks on one
/// runs on the owner's stack too and respects the process's thread share. Its
/// threads work for the thread that builds it, which blocks on it: a panic on
/// them ends as one there would, so within [`seismic_threads::main`] a task's
/// panic ends the process at the panic.
pub fn runtime() -> std::io::Result<tokio::runtime::Runtime> {
    let init = seismic_threads::worker_init();
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(seismic_threads::share().get())
        .enable_all()
        .thread_stack_size(seismic_threads::STACK_BYTES)
        .on_thread_start(init)
        .build()
}
