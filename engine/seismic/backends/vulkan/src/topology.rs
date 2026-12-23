//! The Vulkan backend's description of its devices in the topology's terms
//! (`seismic_topology::VulkanReport`): its memory types, as kinds.

use crate::DeviceHandle;
use seismic_lang::registry::BackendName;
use seismic_topology::{
    Diagnostic, DiagnosticSource, ExecutorKind, HostNode, HostReads, KindMemory, KindReport,
    PciLocation, Reach, VulkanHeap, VulkanMemory, VulkanReport,
};

/// The kinds of `layout`: each usable memory type a kind on its heap (keeping
/// its native Vulkan `memoryTypeIndex` as `id`), omitting types unusable for
/// unprotected buffers (e.g. `PROTECTED`, `LAZILY_ALLOCATED`,
/// `DEVICE_COHERENT_AMD`, `DEVICE_UNCACHED_AMD`). The host maps where the type
/// is mappable, through its caches where it is host-cached, and only the device
/// reaches otherwise.
pub(crate) fn layout_kinds(layout: &crate::MemoryLayout) -> Vec<KindReport> {
    (0u32..)
        .zip(&layout.types)
        .filter(|(_, memory)| memory.usable)
        .map(|(id, memory)| {
            let heap = &layout.heaps[memory.heap as usize];
            KindReport {
                id,
                name: format!("memory type {id}"),
                reach: match (memory.mappable(), memory.host_cached) {
                    (true, true) => Reach::Mapped { reads: HostReads::Cached },
                    (true, false) => Reach::Mapped { reads: HostReads::Uncached },
                    (false, _) => Reach::Device,
                },
                memory: KindMemory::Heap { index: memory.heap as usize, device_local: heap.device_local, bytes: heap.bytes },
            }
        })
        .collect()
}

/// The kinds `info` allocates.
pub(crate) fn kinds(info: &crate::DeviceInfo) -> Vec<KindReport> {
    layout_kinds(&info.memory)
}

/// `layout`'s physical heaps as its report states them. Dynamic
/// `VK_EXT_memory_budget` `heapBudget` is read live through status samples,
/// never frozen into static `DeviceTopology` capacity (#382).
fn heaps(layout: &crate::MemoryLayout) -> Vec<VulkanHeap> {
    layout
        .heaps
        .iter()
        .map(|heap| VulkanHeap {
            bytes: heap.bytes,
            device_local: heap.device_local,
        })
        .collect()
}

/// Every Vulkan device's report, with its handle, which status samples
/// read, and its PCI bus location when reported; why none can be enumerated,
/// as `diagnostics`.
pub fn describe(
    diagnostics: &mut Vec<Diagnostic>,
) -> Vec<(VulkanReport, DeviceHandle, Option<PciLocation>)> {
    tracing::debug!("describing Vulkan topology");
    match crate::discover_reported() {
        Err(error) => {
            tracing::debug!(%error, "Vulkan discovery unavailable");
            diagnostics.push(Diagnostic {
                source: DiagnosticSource::Backend(BackendName::Vulkan),
                message: error.to_string(),
            });
            Vec::new()
        }
        Ok((descriptions, skipped)) => {
            let skipped_count = skipped.len();
            for message in skipped {
                diagnostics.push(Diagnostic {
                    source: DiagnosticSource::Backend(BackendName::Vulkan),
                    message,
                });
            }
            if descriptions.is_empty() && skipped_count == 0 {
                diagnostics.push(Diagnostic::no_device(BackendName::Vulkan));
            }
            tracing::debug!(
                device_count = descriptions.len(),
                skipped_count,
                "described Vulkan topology"
            );
            descriptions
                .iter()
                .map(|description| {
                    (
                        vulkan_report(description),
                        description.handle.clone(),
                        description.info.pci,
                    )
                })
                .collect()
        }
    }
}

/// The Vulkan backend's description of one device.
fn vulkan_report(description: &crate::Description) -> VulkanReport {
    let device = &description.info;
    let kind = match device.device_type {
        crate::DeviceType::Cpu => ExecutorKind::Cpu,
        crate::DeviceType::Integrated => ExecutorKind::IntegratedGpu,
        crate::DeviceType::Discrete => ExecutorKind::DiscreteGpu,
        crate::DeviceType::Other => ExecutorKind::Other,
    };
    VulkanReport {
        uuid: device.uuid,
        kind,
        memory_is_host: (device.device_type != crate::DeviceType::Other)
            .then(|| device.device_type.memory_is_host()),
        name: device.name.clone(),
        floor: description.floor.clone(),
        driver: format!(
            "vulkan driver {} version {}",
            device.driver_id, device.driver_version
        ),
        max_allocation: device.limits.max_allocation_bytes,
        least_object: crate::memory::least_object(device),
        host_node: HostNode::Any,
        memory: VulkanMemory {
            luid: device.luid,
            heaps: heaps(&device.memory),
            drm: None,
        },
        kinds: kinds(device),
        properties: description
            .properties(&Default::default())
            .ok()
            .map(seismic_lang::device::DeviceProperties::Vulkan),
        has_side_queue: device.side_family.is_some(),
    }
}
