//! What the crate's tests, and its fixtures (`fixtures`) for the tests
//! above it, share.

/// Open executor `id` of `catalog` as every test does: forming through the
/// user store, the one store of the process (`seismic::ProgramStore::user`),
/// so each program is compiled once however many tests and test processes
/// load it, and as a device of its own over unbounded tallies of its stores
/// (`seismic::testing::open_tallied`), with its device store's tally. Tests
/// share a process, and a device of the test's own shares no store counts
/// with another test's, so neither moves the other's room.
pub(crate) fn open_tallied(
    catalog: &seismic::Devices,
    id: seismic::ExecutorId,
) -> Result<(seismic::Device, seismic::memory::Tally), seismic::OpenError> {
    // The test's process reports as an engine process does: a panic that
    // ends it (`seismic::threads`) with every thread's stack, and
    // a hung test with them on SIGUSR1.
    crate::diagnostics::install();
    seismic::testing::open_tallied(catalog, id, Default::default())
}

/// [`open_tallied`] without the tally, for a test that reads no memory.
pub(crate) fn open(catalog: &seismic::Devices, id: seismic::ExecutorId) -> Result<seismic::Device, seismic::OpenError> {
    open_tallied(catalog, id).map(|(device, _)| device)
}

/// Whether a test runs on `backend` ([`seismic::testing::selected`]): the
/// runner requests it or none, and discovery found an available executor
/// of it, which a run that requests it must ([`seismic::testing::selected`]
/// panics otherwise). Such a test runs on each backend this holds for, and
/// fails where an available one does not open.
pub(crate) fn available(devices: &seismic::Devices, backend: seismic::BackendName) -> bool {
    seismic::testing::selected(&devices.topology(), backend).is_some()
}
