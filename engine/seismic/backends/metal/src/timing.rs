//! Metal device timestamps, mapped onto the system mach clock, are evidence
//! of device time only when they lie inside the work's submission envelope.

/// Seconds on the system mach clock, which GPU timestamp samples are
/// mapped onto. CLOCK_UPTIME_RAW is mach_absolute_time in nanoseconds.
pub fn host_seconds() -> f64 {
    unsafe extern "C" {
        fn clock_gettime_nsec_np(clock_id: std::ffi::c_int) -> u64;
    }
    const CLOCK_UPTIME_RAW: std::ffi::c_int = 8;
    // SAFETY: a pure libc clock read.
    unsafe { clock_gettime_nsec_np(CLOCK_UPTIME_RAW) as f64 / 1e9 }
}

/// `[start, end]`, device timestamps on the [`host_seconds`] clock, when it
/// lies inside the submission envelope `[before, after]`: from the host
/// clock immediately before the work's first commit to a reading after it
/// completed, widened on each side by `uncertainty`, how far the mapping of
/// device timestamps onto the host clock may err. Missing or stale
/// timestamps are an error, not zero time or host time.
pub(crate) fn checked_interval(
    before: f64,
    start: f64,
    end: f64,
    after: f64,
    uncertainty: f64,
) -> Result<(f64, f64), String> {
    if start.is_finite() && end.is_finite() && start > 0.0
        && before - uncertainty <= start && start <= end && end <= after + uncertainty {
        Ok((start, end))
    } else {
        Err(format!("Metal device timestamp interval [{start}, {end}] is invalid \
            within submission envelope [{before}, {after}] ± {uncertainty} s on the system mach clock"))
    }
}
