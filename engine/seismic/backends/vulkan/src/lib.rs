//! Seismic's Vulkan backend: the direct native route only. Authored GLSL compute
//! kernels are formed to SPIR-V with the statically linked glslang, sealed
//! for Seismic's numerical environment, validated with SPIRV-Tools and run on
//! one queue of the opened device through ash.
//!
//! There is no planned route: this crate implements no compiler target.

#![cfg_attr(
    test,
    allow(
        clippy::disallowed_methods,
        reason = "tests start threads of their own; the code they test starts its threads through seismic-threads"
    )
)]

mod device;
mod device_info;
pub mod direct;
pub mod formation;
mod graph_cost;
mod instance;
mod memory;
mod numbering;
pub mod probe;
pub mod seal;
pub mod toolchain;
pub mod topology;
pub mod transfer;
mod uniformity;

pub use ash::vk;
pub use device::{Device, DeviceHandle, HeapBudget, MemoryBudget, OpenError};
pub use device_info::{
    floor_probe_failure, stored_floor_probe_failure, Allocation, Description, DeviceInfo,
    DeviceType, FormationTarget, Limits, MemoryHeap, MemoryLayout, MemoryType, Probed, Properties,
    SUBGROUP_WIDTH,
};
pub use graph_cost::{graph_cost, UNMEASURED as UNMEASURED_GRAPH_COST};

/// The programs of one opened device under its toolchain: the one way the
/// backend's code forms a program (the runtime's program former, over the
/// process's program store).
pub type VulkanPrograms = std::sync::Arc<dyn seismic_native_target::Programs<toolchain::VulkanToolchain>>;
pub use instance::LoaderError;
pub use memory::{Buffer, MemoryStores, ReconcileHeadroom};

/// Enumerate the physical devices against the floor, from their reported
/// properties alone: discovery opens no logical device. GPUs come first, so
/// the first device of the backend is a GPU when there is one.
pub fn discover() -> Result<Vec<Description>, LoaderError> {
    discover_reported().map(|(descriptions, _)| descriptions)
}

/// Enumerate every Vulkan 1.3+ physical device alongside diagnostic messages
/// for devices skipped (pre-1.3 drivers or per-device query failures) so one
/// unusable physical device cannot prevent discovering healthy ones.
pub(crate) fn discover_reported() -> Result<(Vec<Description>, Vec<String>), LoaderError> {
    discover_with(instance::instance()?)
}

/// Re-enumerate physical devices on a freshly created Vulkan instance,
/// bypassing any cached instance that may have been poisoned by a GPU driver
/// timeout / TDR.
pub(crate) fn discover_fresh() -> Result<Vec<Description>, LoaderError> {
    discover_with(instance::fresh()?).map(|(descriptions, _)| descriptions)
}

fn discover_with(
    instance: std::sync::Arc<instance::Instance>,
) -> Result<(Vec<Description>, Vec<String>), LoaderError> {
    let physical_devices = instance.physical_devices()?;
    let mut descriptions = Vec::with_capacity(physical_devices.len());
    let mut skipped = Vec::new();
    for (index, physical) in physical_devices.into_iter().enumerate() {
        match device_info::describe(&instance, physical) {
            Ok(device_info::Described::Device(description)) => descriptions.push(description),
            Ok(device_info::Described::UnsupportedVersion { name, api_version }) => {
                skipped.push(format!(
                    "{name}: supports Vulkan {}.{}.{}; Vulkan 1.3 is required",
                    vk::api_version_major(api_version),
                    vk::api_version_minor(api_version),
                    vk::api_version_patch(api_version),
                ));
            }
            Err(error) => {
                tracing::warn!(
                    index,
                    %error,
                    "failed to describe Vulkan physical device; skipping"
                );
                skipped.push(format!("physical device {index}: {error}"));
            }
        }
    }
    descriptions.sort_by_key(|description| !description.info.is_gpu());
    Ok((descriptions, skipped))
}

/// One tally, bounding nothing, as every store of a device of `info`: a
/// test's, and the probe process's, which allocates only its probes' few
/// buffers and keeps no count of its stores apart.
pub fn unbounded_stores(info: &DeviceInfo) -> MemoryStores {
    let tally: std::sync::Arc<dyn seismic_memory::entry::Store> =
        std::sync::Arc::new(seismic_memory::entry::Tally::unbounded(seismic_topology::StoreIdentity::HostRam));
    let kinds = (0..info.memory.types.len() as u32).map(|kind| (kind, tally.clone())).collect();
    MemoryStores { kinds, host: tally }
}
