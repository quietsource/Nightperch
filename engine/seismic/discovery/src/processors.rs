//! The host's processors as the OS reports them, thread/process pinning, and
//! PCI device NUMA node lookup.

pub use seismic_topology::{Core, HostNode, MemoryNode, PciLocation, Processors};

/// The processors as the OS reports them now: each reading from its
/// sources in order, or its documented value where none answers.
pub fn discover_processors() -> Processors {
    crate::host::processors(&crate::host::LiveSys)
}

/// Place the calling thread on `cpus` (numbers [`Processors`] reports, at
/// least one): it runs on those alone. macOS places no thread on a core it
/// names (its scheduler places every thread), so there the call places
/// nothing; elsewhere an OS that refuses is an error.
pub fn pin(cpus: &[usize]) -> Result<(), String> {
    if cpus.is_empty() {
        return Err("a thread placed on no CPU".into());
    }
    crate::host::pin(cpus)
}

/// Pre-placement processors snapshot held while a [`ProcessPlacement`] is
/// active: one placement at a time in a process.
static PLACED: std::sync::Mutex<Option<Processors>> = std::sync::Mutex::new(None);

/// The host's processors before any active [`ProcessPlacement`] narrowed
/// thread affinity: the live OS reading ([`discover_processors`]) when no
/// placement is held (picking up dynamic container `cpuset` updates), or the
/// pre-placement snapshot captured when the active placement was claimed.
pub fn unplaced_processors() -> Processors {
    if let Some(processors) = PLACED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
    {
        return processors;
    }
    discover_processors()
}

/// The process's placement ([`place_process`]): while it is held, every
/// thread of the process but those [`pin`] placed runs where it placed
/// them; as it drops, every such thread is placed back on the CPUs the
/// process could run on as it was claimed, the threads started meanwhile
/// among them. One is held at a time in a process: its holder owns every
/// thread's CPUs, and what the process may run on reads as its placement
/// until it drops.
#[must_use = "the process's placement lasts as long as it is held"]
pub struct ProcessPlacement {
    every: Vec<usize>,
}

/// Restore the process's original CPU affinity `every`, falling back to its
/// intersection with currently online topology CPUs if direct restoration fails
/// (for instance, if a CPU was offlined while the placement was held).
fn restore_affinity(
    every: &[usize],
    mut apply: impl FnMut(&[usize]) -> Result<(), String>,
    online_nodes: impl FnOnce() -> Vec<MemoryNode>,
) {
    if apply(every).is_err() {
        let online: std::collections::BTreeSet<usize> = online_nodes()
            .iter()
            .flat_map(|node| &node.cores)
            .flat_map(|core| &core.threads)
            .copied()
            .collect();
        let restore: Vec<usize> = every
            .iter()
            .copied()
            .filter(|cpu| online.contains(cpu))
            .collect();
        if !restore.is_empty() {
            let _ = apply(&restore);
        }
    }
}

impl Drop for ProcessPlacement {
    fn drop(&mut self) {
        // Restore best-effort onto the originally allowed CPUs, falling back to
        // their intersection with currently online topology CPUs (never
        // `allowed()`, which reflects the narrowed affinity we are undoing).
        // Never panic inside `Drop`, and always clear `PLACED`.
        restore_affinity(
            &self.every,
            crate::host::place_process,
            || discover_processors().nodes().to_vec(),
        );
        *PLACED
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }
}

/// Clears `PLACED` if setup in [`place_process`] returns early or panics.
struct PlacementClaim;

impl Drop for PlacementClaim {
    fn drop(&mut self) {
        *PLACED
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }
}

/// Place every thread of the process now on `cpus` (numbers [`Processors`]
/// reports, at least one) but those [`pin`] placed, which keep their CPUs,
/// until the returned placement drops; a thread it starts later inherits
/// its starter's placement, so threads a placed thread starts run there
/// too, and one may then be placed elsewhere with [`pin`]. Linux places
/// each of the process's threads (`/proc/self/task`, `sched_setaffinity`),
/// again until a pass finds none it had not placed (one started meanwhile
/// by a thread not yet placed); macOS and Windows place nothing here
/// (macOS's scheduler places every thread; Windows' process mask would
/// bound [`pin`]).
///
/// # Panics
/// While another placement is held: two owners of every thread's CPUs in
/// one process would each size its work from what the other left it, and
/// restore what it found.
pub fn place_process(cpus: &[usize]) -> Result<ProcessPlacement, String> {
    if cpus.is_empty() {
        return Err("a process placed on no CPU".into());
    }
    let processors = discover_processors();
    let every = processors.allowed().iter().copied().collect::<Vec<_>>();
    {
        let mut placed = PLACED
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(
            placed.is_none(),
            "the process is placed already: one placement owns every thread's CPUs at a time (a second serving executor in one process)"
        );
        *placed = Some(processors);
    }
    let claim = PlacementClaim;
    crate::host::place_process(cpus)?;
    std::mem::forget(claim);
    Ok(ProcessPlacement { every })
}

/// The memory node of the device at `location` ([`HostNode`]): Linux's
/// `/sys/bus/pci/devices/<location>.0/numa_node`, or [`HostNode::Any`].
pub fn device_node(location: PciLocation) -> HostNode {
    crate::host::device_node(&crate::host::LiveSys, location)
}
