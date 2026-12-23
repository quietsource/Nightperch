//! The host's processors and the placement of threads on them, a PCI
//! device's memory node, the machine's firmware names, and the PSI files a
//! pressure trigger watches.

use super::super::resolve;
use super::Sys;
use seismic_topology::{
    flat_nodes, Core, DrmMemory, Firmware, HostNode, MemoryNode, PciLocation, Processors,
};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// The PSI files a pressure trigger watches (`crate::pressure`), the ones a
/// sample's pressure level reads: the machine's (`/proc/pressure/memory`)
/// and this process's cgroup v2's `memory.pressure`
/// ([`super::limits::Cgroups::unified`]) where it has one. Each file whose
/// trigger the kernel refuses is left unwatched alone.
pub(crate) fn pressure_files(sys: &impl Sys) -> Vec<PathBuf> {
    let cgroups = super::limits::Cgroups::of_process(sys);
    std::iter::once(PathBuf::from("/proc/pressure/memory"))
        .chain(cgroups.unified().map(|cgroup| cgroup.join("memory.pressure")))
        .collect()
}

/// A Linux CPU or node range list (`0-3,8,10-11`), every part parsed or an
/// error.
pub(super) fn parse_range_list(list: &str) -> Result<Vec<usize>, String> {
    let number = |text: &str| {
        text.parse::<usize>()
            .map_err(|_| format!("{list:?} is no range list"))
    };
    let mut values = Vec::new();
    for part in list.trim().split(',').filter(|part| !part.is_empty()) {
        match part.split_once('-') {
            Some((low, high)) => {
                let (low, high) = (number(low)?, number(high)?);
                if low > high {
                    return Err(format!("{list:?} is no range list"));
                }
                values.extend(low..=high);
            }
            None => values.push(number(part)?),
        }
    }
    Ok(values)
}

/// A Linux PCI `numa_node` file's contents: `-1` is no preference ([`HostNode::Any`]).
fn parse_device_node(text: &str) -> Result<HostNode, String> {
    match text.trim().parse::<i64>() {
        Ok(-1) => Ok(HostNode::Any),
        Ok(node) => usize::try_from(node)
            .map(HostNode::Node)
            .map_err(|_| format!("{text:?} is no node")),
        Err(_) => Err(format!("{text:?} is no node")),
    }
}

/// The nodes sysfs reports (`/sys/devices`): each online node (one node
/// of every online CPU where the kernel has no nodes: no `system/node`),
/// whether it has memory, and its online CPUs grouped into cores by their
/// thread siblings. A hybrid part lists its performance CPUs
/// (`cpu_core/cpus`); where it lists none, the kernel states no core kinds
/// and every core serves.
///
/// Linux guarantees every CPU in a task's affinity mask (`allowed`) is online;
/// if `/sys/devices/system/cpu/online` omits any allowed CPU (for instance
/// when `lxcfs` virtualizes `online` to `0-(N-1)` for a non-contiguous
/// container cpuset like `0,8,13,17,21,22,33,34`), `allowed` is used as the
/// authoritative online set. None where any required sysfs topology file is
/// absent or where the resulting nodes omit any CPU in `allowed`: a partial or
/// mismatched sysfs topology falls back to [`flat_nodes`] over `allowed`.
///
/// # Panics
/// Where a list present does not parse.
fn sysfs_nodes(sys: &impl Sys, allowed: &BTreeSet<usize>) -> Option<Vec<MemoryNode>> {
    let list = |path: &str| -> Option<Vec<usize>> {
        let path = Path::new("/sys/devices").join(path);
        let text = sys.text(&path)?;
        Some(
            parse_range_list(&text)
                .unwrap_or_else(|error| panic!("invariant violated: {}: {error}", path.display())),
        )
    };
    let sysfs_online: BTreeSet<usize> = list("system/cpu/online")?.into_iter().collect();
    let online: &BTreeSet<usize> = if allowed.is_subset(&sysfs_online) {
        &sysfs_online
    } else {
        allowed
    };
    let performance = list("cpu_core/cpus");
    let nodes: Vec<(usize, bool, Vec<usize>)> = match list("system/node/online") {
        Some(indices) => {
            let memory = list("system/node/has_memory")?;
            indices
                .into_iter()
                .map(|index| {
                    Some((
                        index,
                        memory.contains(&index),
                        list(&format!("system/node/node{index}/cpulist"))?,
                    ))
                })
                .collect::<Option<_>>()?
        }
        None => vec![(0, true, online.iter().copied().collect())],
    };
    let built: Vec<MemoryNode> = nodes
        .into_iter()
        .map(|(id, memory, cpus)| {
            let mut cores: Vec<Core> = Vec::new();
            for cpu in cpus.into_iter().filter(|cpu| online.contains(cpu)) {
                let mut threads =
                    list(&format!("system/cpu/cpu{cpu}/topology/thread_siblings_list"))?;
                threads.retain(|thread| online.contains(thread));
                threads.sort_unstable();
                if !threads.is_empty() && !cores.iter().any(|core| core.threads == threads) {
                    let performance = performance
                        .as_ref()
                        .is_none_or(|performance| performance.contains(&cpu));
                    cores.push(Core { threads, performance });
                }
            }
            Some(MemoryNode { id, memory, cores })
        })
        .collect::<Option<_>>()?;
    let covered: BTreeSet<usize> = built
        .iter()
        .flat_map(|node| &node.cores)
        .flat_map(|core| &core.threads)
        .copied()
        .collect();
    if !allowed.is_subset(&covered) {
        return None;
    }
    Some(built)
}

/// Allowed CPUs parsed from `/proc/self/status`'s `Cpus_allowed_list:` line,
/// used as a fallback if `sched_getaffinity` is refused (e.g. seccomp).
fn status_allowed_cpus(sys: &impl Sys) -> Option<BTreeSet<usize>> {
    let status = sys.text(Path::new("/proc/self/status"))?;
    let list = status
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))?;
    let cpus: BTreeSet<usize> = parse_range_list(list).ok()?.into_iter().collect();
    (!cpus.is_empty()).then_some(cpus)
}

/// The host's processors (`crate::processors`):
/// - its nodes: sysfs's ([`sysfs_nodes`]); where sysfs
///   reports none, one node holding the CPUs the process may run on
///   ([`flat_nodes`]);
/// - the CPUs the process may run on: its affinity (`sched_getaffinity`),
///   else `/proc/self/status`'s `Cpus_allowed_list`; where the OS states none,
///   as many as its quota, numbered from 0;
/// - its quota ([`Sys::parallelism`], `seismic_threads::quota`): the
///   affinity under the cgroup's CPU quota (`cpu.max`), which a container's
///   `--cpus` sets apart from its affinity (20.48 CPUs of a 128-CPU
///   affinity).
///
/// # Panics
/// Where the OS reports processors that contradict themselves, or an
/// affinity of no CPU.
pub(crate) fn processors(sys: &impl Sys) -> Processors {
    let parallelism = sys.parallelism();
    let allowed = resolve(
        &[
            ((), &|| sys.affinity()),
            ((), &|| status_allowed_cpus(sys)),
        ],
        (),
        || (0..parallelism.get()).collect(),
    )
    .0;
    let nodes = resolve(&[((), &|| sysfs_nodes(sys, &allowed))], (), || {
        flat_nodes(&allowed)
    })
    .0;
    Processors::new(nodes, allowed, parallelism)
        .unwrap_or_else(|error| panic!("invariant violated: the processors the OS reports: {error}"))
}

/// `sched_setaffinity` of every thread of the process (`/proc/self/task`)
/// but those [`pin`] placed to `cpus`, coordinated through
/// [`seismic_threads::affinity::place_process`].
pub(crate) fn place_process(cpus: &[usize]) -> Result<(), String> {
    seismic_threads::affinity::place_process(cpus)
}

/// `sched_setaffinity` of the calling thread to `cpus`, which [`place_process`]
/// then leaves where it is, coordinated through
/// [`seismic_threads::affinity::pin`].
pub(crate) fn pin(cpus: &[usize]) -> Result<(), String> {
    seismic_threads::affinity::pin(cpus)
}

/// The PCI function's `numa_node` (`crate::processors::device_node`): that
/// node where it is one (0 or more); no preference ([`HostNode::Any`]) where
/// it is `-1` (firmware giving no proximity, a single-node host), absent
/// (WSL2's GPU, on a paravirtual bus) or refused.
///
/// # Panics
/// Where the `numa_node` present names no node.
pub(crate) fn device_node(sys: &impl Sys, location: PciLocation) -> HostNode {
    let PciLocation { domain, bus, device } = location;
    let path = format!("/sys/bus/pci/devices/{domain:04x}:{bus:02x}:{device:02x}.0/numa_node");
    resolve(
        &[((), &|| {
            let text = sys.text(Path::new(&path))?;
            Some(
                parse_device_node(&text)
                    .unwrap_or_else(|error| panic!("invariant violated: {path}: {error}")),
            )
        })],
        (),
        || HostNode::Any,
    )
    .0
}

/// Structural DRM memory limits reported by the Linux `amdgpu` kernel driver
/// in sysfs (`mem_info_vram_total`, `mem_info_gtt_total`) for the PCI device
/// at `location`. Scans PCI functions `0..8` so multifunction APU bridges are
/// matched cleanly, and returns `None` on non-`amdgpu` drivers (Intel
/// `i915`/`xe`, NVIDIA, software) or when sysfs is unavailable.
pub(crate) fn device_drm_memory(sys: &impl Sys, location: PciLocation) -> Option<DrmMemory> {
    let PciLocation { domain, bus, device } = location;
    for function in 0..8u8 {
        let base = format!("/sys/bus/pci/devices/{domain:04x}:{bus:02x}:{device:02x}.{function}");
        let vram_path = format!("{base}/mem_info_vram_total");
        let gtt_path = format!("{base}/mem_info_gtt_total");
        let (Some(vram_text), Some(gtt_text)) = (
            sys.text(Path::new(&vram_path)),
            sys.text(Path::new(&gtt_path)),
        ) else {
            continue;
        };
        let (Ok(vram_total), Ok(gtt_total)) = (
            vram_text.trim().parse::<u64>(),
            gtt_text.trim().parse::<u64>(),
        ) else {
            continue;
        };
        if vram_total > 0 || gtt_total > 0 {
            return Some(DrmMemory { vram_total, gtt_total });
        }
    }
    None
}

/// The machine's names (`seismic_topology::SystemIdentity`): DMI's system and
/// chassis fields (`/sys/devices/virtual/dmi/id`), and a board's device-tree
/// model (`/proc/device-tree/model`) as its name where DMI names no product.
/// A field missing or refused reads as nothing.
pub(crate) fn firmware(sys: &impl Sys) -> Firmware {
    let read = |path: &str| resolve(&[((), &|| sys.bytes(Path::new(path)))], (), Vec::new).0;
    let dmi = |field: &str| read(&format!("/sys/devices/virtual/dmi/id/{field}"));
    let model = dmi("product_name");
    let name = match seismic_topology::label(&model) {
        Some(_) => Vec::new(),
        None => read("/proc/device-tree/model"),
    };
    Firmware {
        manufacturer: dmi("sys_vendor"),
        model,
        family: dmi("product_family"),
        version: dmi("product_version"),
        chassis_type: String::from_utf8_lossy(&dmi("chassis_type"))
            .trim()
            .parse()
            .ok(),
        name,
    }
}
