//! Single-owner discrete GPU host-aperture reserve and room policy.
//!
//! Discrete GPUs map `Contract::Shared` / `BankTier::Host` storage through a
//! driver-capped non-local host aperture:
//! - Windows WDDM (`DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL`, typically 50% of
//!   system RAM, reported statically by `DXGI_ADAPTER_DESC1::SharedSystemMemory`
//!   and dynamically by `IDXGIAdapter3::QueryVideoMemoryInfo` or Vulkan
//!   `VK_EXT_memory_budget`).
//! - Non-WDDM discrete Vulkan (e.g. Linux AMDGPU/RADV GTT heap bounded by
//!   `ttm.pages_limit`, or NVIDIA Vulkan non-device-local heap).
//!
//! Static assessment, device-free live preview, opened-device planning, and
//! runtime `Device::host_tier_headroom()` all call the functions here so the
//! reserve and usable ceiling never diverge across layers.

const MIB: u64 = 1 << 20;

/// Minimum non-device-local headroom reserved on Vulkan for driver command
/// buffers, indirect buffers, and descriptor pools during `vkQueueSubmit2`.
const VULKAN_COMMAND_SUBMIT_HEADROOM_MIN: u64 = 16 * MIB;

/// Minimum submission and driver headroom reserved on a `DEVICE_LOCAL` heap of
/// a multi-heap unified APU (`host_tier_heap.is_none()` and `device_heaps.len() > 1`).
const UNIFIED_MULTI_HEAP_DL_RESERVE_MIN: u64 = 64 * MIB;
/// Upper cap on submission and driver headroom reserved on a `DEVICE_LOCAL`
/// heap of a multi-heap unified APU.
const UNIFIED_MULTI_HEAP_DL_RESERVE_MAX: u64 = 512 * MIB;

/// Submission, staging, control-word, and WDDM VidMm non-local headroom
/// reserved below a Windows WDDM non-local (Shared GPU Memory) budget:
///
/// `(budget / 16).clamp(256 MiB, 1024 MiB).min(budget)`
///
/// Continuous and strictly monotone in `budget` (both the reserve and
/// `budget - reserve` are non-decreasing):
/// - 8 GiB shared (16 GiB RAM) -> 512 MiB reserve -> 7.5 GiB usable
/// - 16 GiB shared (32 GiB RAM) -> 1024 MiB reserve -> 15 GiB usable
/// - 32 GiB shared (64 GiB RAM) -> 1024 MiB reserve -> 31 GiB usable
pub const fn wddm_non_local_reserve(budget: u64) -> u64 {
    let raw = budget / 16;
    let clamped = if raw < 256 * MIB {
        256 * MIB
    } else if raw > 1024 * MIB {
        1024 * MIB
    } else {
        raw
    };
    if clamped < budget { clamped } else { budget }
}

/// Live `(available, excess)` headroom on a Windows WDDM non-local shared GPU
/// memory segment (`DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL`), keeping
/// [`wddm_non_local_reserve`] free and guarding against lagging
/// `CurrentUsage` via `tracked_registered`.
///
/// Returns `None` when `budget == 0` (no non-local cap reported).
pub const fn wddm_non_local_room(
    budget: u64,
    current_usage: u64,
    tracked_registered: u64,
) -> Option<(u64, u64)> {
    if budget == 0 {
        return None;
    }
    let reserve = wddm_non_local_reserve(budget);
    let effective_usage = if current_usage > tracked_registered {
        current_usage
    } else {
        tracked_registered
    };
    let limit = budget.saturating_sub(reserve);
    Some((
        limit.saturating_sub(effective_usage),
        effective_usage.saturating_sub(limit),
    ))
}

/// Live available headroom on a Windows WDDM non-local shared GPU memory
/// segment ([`wddm_non_local_room`]).
pub const fn wddm_non_local_headroom(
    budget: u64,
    current_usage: u64,
    tracked_registered: u64,
) -> Option<u64> {
    match wddm_non_local_room(budget, current_usage, tracked_registered) {
        Some((available, _)) => Some(available),
        None => None,
    }
}

/// Non-device-local headroom reserved on Vulkan for unallocated future
/// submission objects: double-buffered staging, one upload slab, and bounded
/// command-buffer / descriptor-pool margin.
pub const fn vulkan_non_device_local_submit_reserve(
    device_local_bytes: u64,
    least_object: u64,
) -> u64 {
    let target = if device_local_bytes > 0 {
        device_local_bytes / 1024
    } else {
        16 * MIB
    };
    let clamped = if target < MIB {
        MIB
    } else if target > 64 * MIB {
        64 * MIB
    } else {
        target
    };
    let staging_unit = clamped - (clamped % 256);
    let staging_bound = staging_unit.saturating_mul(2);
    let upload_bound = if least_object > staging_unit {
        least_object
    } else {
        staging_unit
    };
    let command_bound = if staging_unit > VULKAN_COMMAND_SUBMIT_HEADROOM_MIN {
        staging_unit
    } else {
        VULKAN_COMMAND_SUBMIT_HEADROOM_MIN
    };
    staging_bound
        .saturating_add(upload_bound)
        .saturating_add(command_bound)
}

/// Single-owner submission and driver headroom reserved on a `DEVICE_LOCAL`
/// heap of a multi-heap unified APU (`host_tier_heap.is_none()` and
/// `device_heaps.len() > 1`, e.g. Linux RADV Vega 11 exposing a 9.10 GiB
/// `DEVICE_LOCAL` heap paired with a 4.55 GiB non-device-local heap, or
/// multi-heap Windows AMD APUs).
///
/// Prevents storage pools and granule blocks from packing the `DEVICE_LOCAL`
/// heap to ~99.9% and starving `amdgpu_cs_ioctl` / TTM BO validation
/// (`VK_ERROR_DEVICE_LOST`, Issue #615), while spilling remaining allocations
/// cleanly onto the sibling unified heap in `device_heaps`.
///
/// Formula:
/// `max(heap_budget / 32, vulkan_non_device_local_submit_reserve(device_local_bytes, least_object))`
/// clamped to `[64 MiB, 512 MiB]` and bounded by `heap_budget / 4` so small
/// BIOS carve-out heaps (e.g. 256 MiB) keep at least 75% usable.
/// Both the reserve and `heap_budget - reserve` are continuous and monotone
/// non-decreasing in `heap_budget`.
pub const fn unified_multi_heap_device_local_reserve(
    heap_budget: u64,
    device_local_bytes: u64,
    least_object: u64,
) -> u64 {
    let vk_submit = vulkan_non_device_local_submit_reserve(device_local_bytes, least_object);
    let proportional = heap_budget / 32;
    let raw = if proportional > vk_submit {
        proportional
    } else {
        vk_submit
    };
    let clamped = if raw < UNIFIED_MULTI_HEAP_DL_RESERVE_MIN {
        UNIFIED_MULTI_HEAP_DL_RESERVE_MIN
    } else if raw > UNIFIED_MULTI_HEAP_DL_RESERVE_MAX {
        UNIFIED_MULTI_HEAP_DL_RESERVE_MAX
    } else {
        raw
    };
    let quarter = heap_budget / 4;
    if clamped < quarter { clamped } else { quarter }
}

/// Canonical reserve withheld below a discrete GPU's host-RAM aperture
/// (`GrantKind::DiscreteHostAperture`):
/// - Windows WDDM (CUDA or Vulkan): `max(wddm_non_local_reserve(budget), vulkan_submit_reserve)`
///   (equals `wddm_non_local_reserve(budget)` on every real GPU).
/// - Non-WDDM discrete Vulkan (Linux RADV GTT / NVIDIA):
///   `vulkan_non_device_local_submit_reserve`.
/// - Always bounded by `budget`.
pub const fn discrete_host_aperture_reserve(
    is_wddm: bool,
    budget: u64,
    device_local_bytes: u64,
    vulkan_least_object: Option<u64>,
) -> u64 {
    let vk_reserve = match vulkan_least_object {
        Some(least_object) => vulkan_non_device_local_submit_reserve(device_local_bytes, least_object),
        None => 0,
    };
    let base = if is_wddm {
        let wddm = wddm_non_local_reserve(budget);
        if wddm > vk_reserve { wddm } else { vk_reserve }
    } else {
        vk_reserve
    };
    if base < budget { base } else { budget }
}

/// Usable ceiling of a discrete GPU's host-RAM aperture given a raw `budget`
/// (static grant size or live remaining budget):
/// `budget - discrete_host_aperture_reserve(...)`.
pub const fn discrete_host_aperture_usable(
    is_wddm: bool,
    budget: u64,
    device_local_bytes: u64,
    vulkan_least_object: Option<u64>,
) -> u64 {
    budget.saturating_sub(discrete_host_aperture_reserve(
        is_wddm,
        budget,
        device_local_bytes,
        vulkan_least_object,
    ))
}
