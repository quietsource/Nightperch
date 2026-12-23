//! The single memory budget owner for static catalog assessment, device-free
//! load preview, and opened-device planning / loading, together with the
//! load's once-decided [`PlanForm`].
//!
//! Every fit, room, and host-left calculation goes exclusively through
//! [`AssessmentMemoryCharge::store_demands`] against one [`MemoryBudget`]:
//! - [`MemoryBudget::stable`]: structural capacity (`available == capacity`),
//!   used only by cached static catalog assessment.
//! - [`MemoryBudget::live_status`]: live headroom from a `seismic::Status`
//!   snapshot (`FitMode::Live`), used by device-free load preview.
//! - [`MemoryBudget::live_ledger`]: live headroom from an opened device's
//!   settled `DeviceReading` and `DeviceLedgers` (`room_after` + `held`), used
//!   by opened-device Prepare and Load.
//! - [`MemoryBudget::fixed`]: synthetic budget for unit tests.

use super::{AssessmentFit, AssessmentFitVerdict, AssessmentMemoryCharge, ExecutionPlanDraft, PlannedDevice, StoreDemands};
use crate::assessment::DomainFit;
use crate::memory::headroom::{
    discrete_host_aperture, discrete_host_aperture_static, static_os_ram_usable,
    streamable_resident_cushion, StoreHeadroomInput, StoreReservePolicy,
};
use crate::memory::ledger::{DeviceLedgers, DeviceReading};
use crate::platform::{DomainRole, Fit, FitMode, SelectedDevice, is_unified_host};
use crate::PlanError;
use seismic::{Contract, DeviceTopology, Executor, Status, StoreId};
use serde::{Deserialize, Serialize};
use std::num::NonZeroU64;

/// Whether a load holds its model's experts whole-resident or streams them
/// through an expert bank.
///
/// Decided once at load preview against [`MemoryBudget::live_status`], stamped
/// onto `ExecutionManifest`, included in `prepared_key`, and honored without
/// toggling across Prepare and Load.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PlanForm {
    /// Experts held whole (either in a whole bank or as resident weights).
    Whole,
    /// Experts streamed through an expert bank sized to live memory.
    Streamed,
}

/// Memory budget for one physical store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoreBudget {
    /// Store identity in the topology (`None` only for synthetic
    /// [`MemoryBudget::fixed`] budgets).
    pub store: Option<StoreId>,
    pub role: DomainRole,
    pub capacity: u64,
    pub available: u64,
}

/// A whole plan's fit against a [`MemoryBudget`]: the device allocation
/// store's available room, what the plan requires there, and how far the plan
/// is short and in which store role (with that limiting store's exact
/// `required` and `available`), if it does not fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WholeFit {
    /// Device allocation store available room.
    pub available: u64,
    /// Device allocation store bytes required by the plan.
    pub needed: u64,
    /// Deficit in the limiting store, or `None` when the plan fits.
    pub short: Option<NonZeroU64>,
    /// Role of the limiting store when `short` is `Some`.
    pub limiting: Option<DomainRole>,
    /// Required bytes in the limiting store (or device store when fitting).
    pub limiting_required: u64,
    /// Available bytes in the limiting store (or device store when fitting).
    pub limiting_available: u64,
    /// Whether `short` was caused by a single allocation exceeding
    /// `max_allocation_bytes` rather than total store capacity/room.
    pub single_allocation_short: bool,
}

/// The single memory budget owner shared by static assessment, device-free
/// load preview, and opened-device planning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryBudget {
    /// The executor's device allocation store. On unified memory (Metal, CPU),
    /// host RAM is this store and `host` is `None`.
    pub device: StoreBudget,
    /// Separate host RAM store on split (discrete GPU) topologies; `None` on
    /// unified memory.
    pub host: Option<StoreBudget>,
    /// Physical host RAM budget on unified Metal where `device` is bounded by
    /// the wired GPU working-set ceiling (`HostGrant::Wired`). Enforces
    /// `device + host <= unified_host_ram` beside `device <= self.device` so
    /// unwired Rust host heap (`host_bytes`) is charged against host RAM
    /// supply rather than Metal's wired ceiling.
    pub unified_host_ram: Option<StoreBudget>,
    /// OS-managed host RAM budget on asymmetric BIOS-split unwired unified GPUs
    /// (`dedicated > 0`, e.g. Windows Strix Halo 96 GiB BIOS VRAM + 32 GiB
    /// OS RAM) where host-only allocations (`host_bytes`: Rust runtime,
    /// vocabulary, compiled pipelines, sealed/bound graphs, `HostTable`)
    /// cannot reside in BIOS-dedicated VRAM. Enforces
    /// `host <= unified_os_ram` beside `device + host <= self.device`.
    pub unified_os_ram: Option<StoreBudget>,
    /// Live immediate-supply wired headroom (`immediate_supply - pinned_reserve`,
    /// excluding `cold_reclaimable`) on unified Metal (`HostGrant::Wired`).
    /// Used by [`Self::for_streamable_whole`] so a streamable MoE never locks
    /// all experts permanently into wired RAM by spending other apps'
    /// compressed/swapped pages (`cold_reclaimable`) when it can stream cleanly
    /// within immediate supply. `None` on static budgets and non-wired stores.
    wired_immediate_available: Option<u64>,
    /// Elastic-bank device ceiling (`bank_budget()` / `import_room()` on live
    /// ledgers, or `DiscreteCacheReservePolicy::safe_occupancy` on static and
    /// device-free live status budgets) for discrete GPUs whose elastic bank
    /// reserve sits below full resident `device.available` (e.g. Windows WDDM
    /// `WddmLocal` and Linux Vulkan `TtmSpill`). Used by
    /// [`Self::for_elastic_bank`] so `settle_bank_at` and
    /// `fit_bank_slots_at_paths` bound elastic slots above the bank floor
    /// without restricting resident or bank-floor admissibility.
    bank_device_available: Option<u64>,
    /// Worker process's already-resident untracked host footprint
    /// (`phys_footprint - ledger_allocated`) at the reading, bounded per
    /// charge to the subset of `host_process` that can already be resident
    /// (`runtime + vocabulary`, plus `programs` once [`Self::programs_prepared`])
    /// so post-open allocations (`programs`, sealed/bound graphs, host tables)
    /// are never erased and phantom headroom is never fabricated.
    own_host_credit: u64,
    /// Whether `prepare_programs` has already loaded native kernels into this
    /// process, allowing [`Self::own_host_credit`] to overlap with
    /// `HostProcessBytes::programs`.
    programs_prepared: bool,
    /// Whether `place_whole_streamable` may fall back to startup-only resident
    /// admission when live headroom sits below structural capacity: true only
    /// on OS-reclaimable unified RAM (macOS Metal `WiredUnified` and CPU-only
    /// `Host`), false on discrete GPUs (`host.is_some()`) and driver-grant-capped
    /// unwired unified APUs (Linux `amdgpu` TTM / Windows WDDM `UnwiredUnified`),
    /// where admitting non-elastic `WholeForm::Resident` above live headroom
    /// exhausts kernel TTM/WDDM pages rather than reclaiming OS page cache (#612).
    allows_startup_fallback: bool,
    /// OS active reclaim band (`HostSample::reclaim_band`, `0` on discrete VRAM
    /// and synthetic fixed budgets) used by [`Self::for_streamable_resident`] to
    /// derive the inelastic operating cushion alongside store `capacity`.
    reclaim_band: u64,
    /// Maximum size of a single device allocation (`executor.limits().max_allocation`).
    /// Every single allocation (workspace arena, prefill arena, weight tensor,
    /// state slab, graph slot buffer, upload staging) must fit within this ceiling.
    pub max_allocation_bytes: u64,
}

impl MemoryBudget {
    /// Static capacity budget (`FitMode::Stable`, `available == capacity`).
    ///
    /// Used only by cached static catalog assessment.
    pub fn stable(
        topology: &DeviceTopology,
        executor: &Executor,
        status: &Status,
    ) -> Result<Self, PlanError> {
        Self::from_fit(topology, executor, status, FitMode::Stable)
    }

    /// Static capacity budget for a planned device at its selection reading.
    pub fn of_stable(device: &PlannedDevice) -> Result<Self, PlanError> {
        Self::stable(device.topology(), device.executor(), device.status())
    }

    /// Static capacity budget for a selected device at its selection reading.
    pub fn of_selected_stable(selected: &SelectedDevice) -> Result<Self, PlanError> {
        Self::stable(&selected.reading.topology, &selected.info, &selected.reading.status)
    }

    /// Live headroom budget from a device-free `Status` snapshot
    /// (`FitMode::Live`: `host.supply.total()` bounded by `grant_left`).
    ///
    /// Used by device-free Load Preview.
    pub fn live_status(
        topology: &DeviceTopology,
        executor: &Executor,
        status: &Status,
    ) -> Result<Self, PlanError> {
        Self::from_fit(topology, executor, status, FitMode::Live)
    }

    /// Live headroom budget for a selected device at its selection reading.
    pub fn of_selected_live(selected: &SelectedDevice) -> Result<Self, PlanError> {
        Self::live_status(&selected.reading.topology, &selected.info, &selected.reading.status)
    }

    /// Live headroom budget from an opened device's settled `DeviceReading`
    /// and `DeviceLedgers`: `reading.room_after(ledgers).device.room() + held`
    /// (and host room on split GPUs).
    ///
    /// `held` is device bytes the load already holds that the charges it prices
    /// count too (e.g. `AttestedPrograms::DEVICE_BYTES` during `finalize_readout`).
    pub fn live_ledger(
        topology: &DeviceTopology,
        executor: &Executor,
        reading: &DeviceReading,
        ledgers: &DeviceLedgers,
        held: u64,
    ) -> Self {
        let at = reading.room_after(ledgers);
        let host_ram = topology.host_ram().id();
        let unified_host = is_unified_host(topology, executor);
        let device_path = (!unified_host).then(|| {
            executor
                .paths(Contract::DeviceOnly)
                .first()
                .and_then(|id| topology.access_path(*id))
                .expect("invariant violated: executor has no device storage path")
        });
        let device_store = device_path.map_or(host_ram, |path| path.store());
        let device_available = if at.device.is_unwired_unified_host() {
            at.device.unwired_uma_settlement_room().saturating_add(held)
        } else {
            at.device.room().saturating_add(held)
        };
        let device_capacity = match device_path.and_then(|path| path.grant()) {
            Some(grant) => at.device.capacity().min(grant.bytes.value).max(device_available),
            None => at.device.capacity(),
        };
        let device = StoreBudget {
            store: Some(device_store),
            role: DomainRole::Allocation,
            capacity: device_capacity,
            available: device_available,
        };
        let host = if unified_host {
            None
        } else {
            let h = at
                .host
                .as_ref()
                .expect("invariant violated: split store demands require a host room reading");
            let capacity = match discrete_host_aperture_static(topology, executor) {
                Some(cap) => h.capacity().min(cap),
                None => h.capacity(),
            };
            let mut available = h.pinned_room().min(capacity);
            if let Some(live_aperture) = reading.host_aperture_room() {
                available = available.min(live_aperture);
            }
            Some(StoreBudget {
                store: Some(host_ram),
                role: DomainRole::Staging,
                capacity,
                available,
            })
        };
        let unified_host_ram = (unified_host && at.device.wired_limit().is_some()).then(|| {
            let host_available = at.device.host_room().saturating_add(held);
            StoreBudget {
                store: Some(host_ram),
                role: DomainRole::Allocation,
                capacity: at.device.host_capacity().max(host_available),
                available: host_available,
            }
        });
        let unified_os_ram = (unified_host && at.device.dedicated() > 0).then(|| {
            let os_available = at.device.os_ram_room();
            StoreBudget {
                store: Some(host_ram),
                role: DomainRole::Staging,
                capacity: at.device.os_ram_capacity().max(os_available),
                available: os_available,
            }
        });
        let wired_immediate_available = (unified_host && at.device.wired_limit().is_some())
            .then(|| at.device.pinned_room().saturating_add(held).min(device_available));
        let bank_device_available = if at.device.is_unwired_unified_host() {
            Some(device_available)
        } else if at.device.bank_budget() < at.device.budget() {
            Some(at.device.import_room().saturating_add(held).min(device_available))
        } else {
            None
        };
        let allows_startup_fallback = host.is_none() && !at.device.is_unwired_unified_host();
        let reclaim_band = at.device.reclaim_band();
        let max_allocation_bytes = executor.limits().max_allocation.bytes();
        Self {
            device,
            host,
            unified_host_ram,
            unified_os_ram,
            wired_immediate_available,
            bank_device_available,
            own_host_credit: 0,
            programs_prepared: false,
            allows_startup_fallback,
            reclaim_band,
            max_allocation_bytes,
        }
    }

    /// Synthetic budget with fixed device (and optional host) bytes, for unit
    /// tests.
    pub fn fixed(device: u64, host: Option<u64>) -> Self {
        Self {
            device: StoreBudget {
                store: None,
                role: DomainRole::Allocation,
                capacity: device,
                available: device,
            },
            host: host.map(|bytes| StoreBudget {
                store: None,
                role: DomainRole::Staging,
                capacity: bytes,
                available: bytes,
            }),
            unified_host_ram: None,
            unified_os_ram: None,
            wired_immediate_available: None,
            bank_device_available: None,
            own_host_credit: 0,
            programs_prepared: false,
            allows_startup_fallback: host.is_none(),
            reclaim_band: 0,
            max_allocation_bytes: device,
        }
    }

    /// Override the single-allocation ceiling for unit tests.
    pub fn with_max_allocation_bytes(mut self, bytes: u64) -> Self {
        self.max_allocation_bytes = bytes;
        self
    }

    /// Attach a physical host RAM budget for unified Metal tests where the
    /// wired GPU ceiling (`self.device`) lies below host RAM supply.
    pub fn with_unified_host_ram(mut self, bytes: u64) -> Self {
        self.unified_host_ram = Some(StoreBudget {
            store: self.device.store,
            role: DomainRole::Allocation,
            capacity: bytes,
            available: bytes,
        });
        self
    }

    /// Credit the worker process's already-resident untracked host footprint
    /// (`phys_footprint - ledger_allocated`) back onto the host-RAM budget
    /// (clamped to `capacity` and bounded per charge to the subset of
    /// `host_process` that can already be resident at this phase). At live
    /// load (`device opened`), OS `supply` already excludes the worker's own
    /// resident host memory, while `AssessmentMemoryCharge::host_bytes()`
    /// accounts for the worker's total host memory rather than only its
    /// post-open delta.
    ///
    /// - Before `prepare_programs`, caps the credit at
    ///   `host_process.runtime + host_process.vocabulary` so not-yet-allocated
    ///   `host_process.programs`, sealed/bound graphs, and host tables are
    ///   never erased, and excess process RSS never fabricates headroom.
    /// - On wired-ceiling unified Metal (`self.unified_host_ram.is_some()`),
    ///   credits `unified_host_ram.available` without altering the Metal wired
    ///   ceiling (`self.device`).
    /// - On unwired unified memory (`self.host.is_none()` and
    ///   `self.unified_host_ram.is_none()`, e.g. Linux/Windows CUDA or Vulkan
    ///   UMA), `self.device` IS host RAM, so credits `self.device.available`.
    /// - On split discrete GPUs (`self.host.is_some()`), credits `host.available`
    ///   (capped at `host.capacity`) without altering `self.device` (VRAM).
    pub fn credit_own_host_footprint(mut self, own_untracked: u64) -> Self {
        self.own_host_credit = own_untracked;
        self
    }

    /// [`Self::credit_own_host_footprint`] after `prepare_programs` has
    /// already loaded native kernels into this process, so `own_untracked`
    /// may also overlap with `HostProcessBytes::programs` (while still never
    /// erasing not-yet-allocated sealed/bound graphs or host tables).
    pub fn credit_prepared_host_footprint(mut self, own_untracked: u64) -> Self {
        self.programs_prepared = true;
        self.credit_own_host_footprint(own_untracked)
    }

    fn effective_host_credit(&self, charge: &AssessmentMemoryCharge) -> u64 {
        if self.own_host_credit == 0 {
            return 0;
        }
        let process = charge.bounds.host_process;
        let resident_baseline = process
            .runtime
            .saturating_add(process.vocabulary)
            .saturating_add(if self.programs_prepared { process.programs } else { 0 });
        self.own_host_credit.min(resident_baseline)
    }

    fn credited_for(&self, charge: &AssessmentMemoryCharge) -> Self {
        let credit = self.effective_host_credit(charge);
        if credit == 0 {
            return *self;
        }
        let mut credited = *self;
        if let Some(ram) = credited.unified_host_ram.as_mut() {
            ram.available = ram.available.saturating_add(credit).min(ram.capacity);
        } else if let Some(host) = credited.host.as_mut() {
            host.available = host.available.saturating_add(credit).min(host.capacity);
        } else {
            if let Some(os) = credited.unified_os_ram.as_mut() {
                os.available = os.available.saturating_add(credit).min(os.capacity);
            }
            credited.device.available = credited
                .device
                .available
                .saturating_add(credit)
                .min(credited.device.capacity);
        }
        credited
    }

    /// Whether `place_whole_streamable` may admit `WholeForm::Resident` via
    /// startup-only fallback when live headroom sits below structural capacity.
    pub fn allows_startup_fallback(&self) -> bool {
        self.allows_startup_fallback
    }

    /// Structural capacity of the device allocation store.
    pub fn capacity(&self) -> u64 {
        self.device.capacity
    }

    /// Available bytes in the device allocation store.
    pub fn available(&self) -> u64 {
        self.device.available
    }

    /// Remaining spare bytes in the device allocation store beside
    /// `committed_device_bytes`: uses `capacity` under [`Self::stable`]
    /// (static catalog) and actual live available room under
    /// [`Self::live_status`] / [`Self::live_ledger`] (live admission).
    pub fn device_spare_budget(&self, committed_device_bytes: u64) -> u64 {
        self.device.available.saturating_sub(committed_device_bytes)
    }

    fn from_fit(
        topology: &DeviceTopology,
        executor: &Executor,
        status: &Status,
        mode: FitMode,
    ) -> Result<Self, PlanError> {
        let fit = Fit::new(topology, status);
        let host_ram = topology.host_ram().id();
        let unified_host = is_unified_host(topology, executor);
        let device_placement = fit
            .placement(executor, Contract::DeviceOnly)
            .map_err(|error| PlanError::ResourcePlanning(error.to_string()))?;
        let device_store = if unified_host {
            host_ram
        } else {
            executor
                .paths(Contract::DeviceOnly)
                .first()
                .and_then(|id| topology.access_path(*id))
                .map(|path| path.store())
                .ok_or_else(|| {
                    PlanError::ResourcePlanning("executor has no device storage path".into())
                })?
        };
        let device_user_limit = status.sample.memory_limits.for_store(topology, device_store);
        let device_user_cap = if unified_host {
            status.sample.host.user_cap
        } else {
            device_user_limit.max_bytes
        };
        let os_ram = status
            .sample
            .host
            .total
            .min(topology.host_ram().capacity().value);
        let (device_policy, dedicated) = StoreReservePolicy::from_executor_with_limits(
            topology,
            executor,
            &status.sample.host,
            device_placement.stable_bytes,
            device_user_limit,
        );
        // Physical/OS ceiling before applying `user_cap`, so `StoreReservePolicy::compute`
        // deducts OS/driver scarcity reserves from physical/OS capacity and applies
        // `user_cap` as a final upper bound without double-penalizing tight user caps.
        let os_device_stable_bytes = if device_user_cap.is_some() {
            let mut unclamped_status = status.clone();
            unclamped_status.sample.host.user_cap = None;
            unclamped_status.sample.memory_limits.host.max_bytes = None;
            unclamped_status.sample.memory_limits.vram.max_bytes = None;
            for lim in unclamped_status.sample.memory_limits.devices.values_mut() {
                lim.max_bytes = None;
            }
            Fit::new(topology, &unclamped_status)
                .placement(executor, Contract::DeviceOnly)
                .map_or(device_placement.stable_bytes, |p| p.stable_bytes)
        } else {
            device_placement.stable_bytes
        };
        let os_device_ceiling_bytes = if mode == FitMode::Live && device_user_cap.is_some() {
            let mut unclamped_status = status.clone();
            unclamped_status.sample.host.user_cap = None;
            unclamped_status.sample.memory_limits.host.max_bytes = None;
            unclamped_status.sample.memory_limits.vram.max_bytes = None;
            for lim in unclamped_status.sample.memory_limits.devices.values_mut() {
                lim.max_bytes = None;
            }
            Fit::new(topology, &unclamped_status)
                .placement(executor, Contract::DeviceOnly)
                .map_or(device_placement.ceiling_bytes, |p| p.ceiling_bytes)
        } else {
            device_placement.ceiling_bytes
        };
        let pre_cache_capacity = device_policy.static_pre_cache_capacity_with_limits(
            os_device_stable_bytes,
            os_ram,
            dedicated,
            status.sample.host.user_reserve,
            None,
        );
        let static_device_capacity = device_policy.static_capacity_with_limits(
            os_device_stable_bytes,
            os_ram,
            dedicated,
            status.sample.host.user_reserve,
            device_user_cap,
        );
        let os_static_device_capacity = device_policy.static_capacity_with_limits(
            os_device_stable_bytes,
            os_ram,
            dedicated,
            status.sample.host.user_reserve,
            None,
        );
        let host_fit_opt = if !unified_host || device_policy.is_wired_unified() {
            Some(
                fit.store(host_ram)
                    .map_err(|error| PlanError::ResourcePlanning(error.to_string()))?,
            )
        } else {
            None
        };
        let device_headroom = match mode {
            FitMode::Stable => {
                let immediate_budget = if device_policy.is_wired_unified() {
                    os_ram
                } else {
                    pre_cache_capacity
                };
                let grant = if device_policy.is_unwired_unified() {
                    Some(os_device_stable_bytes)
                } else if unified_host {
                    Some(pre_cache_capacity)
                } else {
                    None
                };
                device_policy.compute(StoreHeadroomInput {
                    total: os_device_stable_bytes,
                    capacity: static_device_capacity,
                    budget: pre_cache_capacity,
                    supply_budget: os_device_stable_bytes,
                    immediate_budget,
                    others: 0,
                    grant,
                    unit: 0,
                    guarantee: 0,
                    cap: None,
                    user_cap: device_user_cap,
                    pressure: None,
                    allow_critical_veto: false,
                })
            }
            FitMode::Live => {
                let (live_grant, dedicated_grant_left) = if device_policy.is_wired_unified() {
                    let wired_grant = match status.sample.host.wired {
                        Some(wired) => {
                            let limit = match wired.limit {
                                seismic::WiredLimit::OsDefault => os_device_stable_bytes,
                                seismic::WiredLimit::Set(bytes) => {
                                    bytes.min(os_device_stable_bytes)
                                }
                            };
                            let reserve = status.sample.host.reclaim_band.min(limit);
                            // Physical RAM conservation: external wired GPU
                            // memory cannot exceed live non-free/non-cache
                            // occupied host RAM (`total - free_beyond_target -
                            // clean_cache`), matching `State::read` so stale
                            // dead-process `AGXAccelerator` counters never
                            // collapse startup `budget_available` to zero while
                            // avoiding 1 s stale `cold_reclaimable` skew.
                            let host_used = u64::try_from(
                                (i128::from(status.sample.host.total)
                                    - i128::from(status.sample.host.supply.free_beyond_target)
                                    - i128::from(status.sample.host.supply.clean_cache))
                                .max(0),
                            )
                            .unwrap_or(status.sample.host.total);
                            let effective_wired = wired.wire_count.min(host_used);
                            limit.saturating_sub(effective_wired).saturating_sub(reserve)
                        }
                        None => os_static_device_capacity,
                    };
                    (Some(wired_grant), None)
                } else if device_policy.is_unwired_unified() {
                    let mut total_left = 0u64;
                    let mut device_local_left = 0u64;
                    let mut has_device_local = false;
                    for path in executor
                        .paths(Contract::DeviceOnly)
                        .iter()
                        .filter_map(|id| topology.access_path(*id))
                    {
                        let Some(cap) = path.grant().map(|g| g.bytes.value) else {
                            continue;
                        };
                        let left = status
                            .grant_left(path)
                            .and_then(Result::ok)
                            .map_or(cap, |r| r.value.min(cap));
                        total_left = total_left.saturating_add(left);
                        if topology
                            .store(path.store())
                            .is_some_and(|s| matches!(s.kind(), seismic::StoreKind::DeviceMemory(_)))
                        {
                            has_device_local = true;
                            device_local_left = device_local_left.saturating_add(left);
                        }
                    }
                    let grant_left = total_left.min(os_device_stable_bytes);
                    (
                        Some(grant_left),
                        has_device_local.then_some(device_local_left),
                    )
                } else {
                    (None, None)
                };
                let dedicated_free = if device_policy.is_unwired_unified() {
                    match dedicated_grant_left {
                        Some(dl_left) => dedicated.min(dl_left),
                        None => live_grant.map_or(dedicated, |grant| dedicated.min(grant)),
                    }
                } else {
                    dedicated
                };
                let host_immediate_supply = u64::try_from(
                    crate::memory::supply::Reading::host(&status.sample.host)
                        .with_dedicated_free(dedicated, dedicated_free)
                        .immediate_supply()
                        .max(0),
                )
                .expect("a store's bytes fit u64");
                let live_ceiling_cap = if device_policy.is_unwired_unified() {
                    os_device_stable_bytes
                } else {
                    os_static_device_capacity
                };
                let mut live_budget = os_device_ceiling_bytes.min(live_ceiling_cap);
                if let Some(grant) = live_grant {
                    live_budget = live_budget.min(grant);
                }
                let immediate_budget = if unified_host {
                    host_immediate_supply
                } else {
                    live_budget
                };
                device_policy.compute(StoreHeadroomInput {
                    total: live_ceiling_cap,
                    capacity: static_device_capacity,
                    budget: live_budget,
                    supply_budget: if unified_host { os_device_ceiling_bytes } else { live_budget },
                    immediate_budget,
                    others: live_ceiling_cap.saturating_sub(live_budget),
                    grant: live_grant,
                    unit: 0,
                    guarantee: 0,
                    cap: None,
                    user_cap: device_user_cap,
                    pressure: status.sample.host.pressure,
                    allow_critical_veto: false,
                })
            }
        };
        let device_available = device_headroom.resident_budget;
        let device_capacity = match mode {
            FitMode::Stable => static_device_capacity,
            FitMode::Live if device_policy.is_unwired_unified() => {
                static_device_capacity.max(device_available)
            }
            FitMode::Live => static_device_capacity,
        };
        let device = StoreBudget {
            store: Some(device_store),
            role: DomainRole::Allocation,
            capacity: device_capacity,
            available: device_available,
        };
        let host = if unified_host {
            None
        } else {
            let host_fit = host_fit_opt.expect("invariant violated: split topology has host_fit");
            let host_aperture = discrete_host_aperture(topology, executor, status, mode);
            let host_capacity = match host_aperture {
                Some(aperture) => host_fit.capacity_bytes.min(aperture.static_usable),
                None => host_fit.capacity_bytes,
            };
            let host_available = match mode {
                FitMode::Stable => host_capacity,
                FitMode::Live => {
                    let host_policy = StoreReservePolicy::host(
                        status.sample.host.reclaim_band,
                        host_capacity,
                    );
                    let host_imm = u64::try_from(
                        crate::memory::supply::Reading::host(&status.sample.host)
                            .immediate_supply()
                            .max(0),
                    )
                    .expect("a store's bytes fit u64");
                    host_policy
                        .compute(StoreHeadroomInput {
                            total: status.sample.host.total,
                            capacity: host_capacity,
                            budget: host_fit.headroom_bytes,
                            supply_budget: host_fit.headroom_bytes,
                            immediate_budget: host_imm,
                            others: status
                                .sample
                                .host
                                .total
                                .saturating_sub(host_fit.headroom_bytes),
                            grant: host_aperture.map(|aperture| aperture.live_usable),
                            unit: 0,
                            guarantee: 0,
                            cap: None,
                            user_cap: status.sample.host.user_cap,
                            pressure: status.sample.host.pressure,
                            allow_critical_veto: false,
                        })
                        .pinned_budget
                        .min(host_capacity)
                }
            };
            Some(StoreBudget {
                store: Some(host_ram),
                role: DomainRole::Staging,
                capacity: host_capacity,
                available: host_available,
            })
        };
        let unified_host_ram = if device_policy.is_wired_unified() {
            let host_fit = host_fit_opt.expect("invariant violated: wired unified has host_fit");
            // Reserve baseline OS working-set headroom in static sizing so
            // Auto (`user_cap = None`) never budgets `device + host` up to
            // 100% of physical RAM on macOS (#620), while preserving the
            // `available == capacity` invariant for `MemoryBudget::stable`.
            let stable_usable = static_os_ram_usable(
                status.sample.host.total,
                status.sample.host.user_reserve,
                status.sample.host.user_cap,
            )
            .min(host_fit.capacity_bytes);
            let (host_capacity, host_available) = match mode {
                FitMode::Stable => (stable_usable, stable_usable),
                FitMode::Live => (
                    stable_usable.max(host_fit.headroom_bytes),
                    host_fit.headroom_bytes,
                ),
            };
            Some(StoreBudget {
                store: Some(host_ram),
                role: DomainRole::Allocation,
                capacity: host_capacity,
                available: host_available,
            })
        } else {
            None
        };
        let unified_os_ram = (unified_host && dedicated > 0).then(|| {
            let stable_usable = static_os_ram_usable(
                os_ram,
                status.sample.host.user_reserve,
                status.sample.host.user_cap,
            );
            let (os_capacity, os_available) = match mode {
                FitMode::Stable => (stable_usable, stable_usable),
                FitMode::Live => {
                    let raw_avail = u64::try_from(
                        crate::memory::supply::Reading::host(&status.sample.host)
                            .immediate_supply()
                            .max(0),
                    )
                    .expect("a store's bytes fit u64");
                    let avail = status
                        .sample
                        .host
                        .user_cap
                        .map_or(raw_avail, |cap| raw_avail.min(cap));
                    (stable_usable.max(avail), avail)
                }
            };
            StoreBudget {
                store: Some(host_ram),
                role: DomainRole::Staging,
                capacity: os_capacity,
                available: os_available,
            }
        });
        let wired_immediate_available = match mode {
            FitMode::Stable => None,
            FitMode::Live => (device_policy.is_wired_unified()
                && status.sample.host.wired.is_some())
            .then(|| device_headroom.pinned_budget.min(device_available)),
        };
        let bank_device_available = (device_headroom.elastic_bank_budget
            < device_headroom.resident_budget)
            .then_some(device_headroom.elastic_bank_budget.min(device_available));
        let allows_startup_fallback = host.is_none() && !device_policy.is_unwired_unified();
        let reclaim_band = device_policy.pinned_reserve(0);
        let max_allocation_bytes = device_headroom.max_allocation_bytes;
        Ok(Self {
            device,
            host,
            unified_host_ram,
            unified_os_ram,
            wired_immediate_available,
            bank_device_available,
            own_host_credit: 0,
            programs_prepared: false,
            allows_startup_fallback,
            reclaim_band,
            max_allocation_bytes,
        })
    }

    /// Budget for deciding whether a streamable MoE should lock all experts
    /// permanently as `PlanForm::Whole` instead of streaming (`PlanForm::Streamed`).
    ///
    /// On unified-memory Metal (`unified_host_ram.is_some()`):
    /// - On live wired-ceiling Metal (`HostGrant::Wired`), bounds
    ///   `device.available` to immediate host supply minus XNU's active
    ///   reclaim band (`wired_immediate_available`, excluding
    ///   `cold_reclaimable`) so a streamable MoE never wires permanently into
    ///   other apps' compressed/swapped pages.
    /// - Enforces the combined unified footprint (`device + host`, including
    ///   post-open compiled Metal programs, sealed/bound graphs, and host
    ///   tables) against `device.available` by collapsing `unified_host_ram`
    ///   (without crediting unwired `own_host_credit` onto the Metal wired
    ///   ceiling), so a streamable MoE whose `device` alone fits by only a few
    ///   MiB while `device + host` exceeds `device.available` cleanly rejects
    ///   `Resident` (`resident_short = Some(...)`) and selects `Streamed`
    ///   instead of failing `target import in host-ram`.
    ///
    /// Unchanged on split discrete GPUs (`host.is_some()`) and unwired unified
    /// stores (which already enforce `device + host <= device.available`).
    pub fn for_streamable_whole(&self) -> Self {
        let mut bounded = *self;
        if let Some(imm) = self.wired_immediate_available {
            bounded.device.available = bounded.device.available.min(imm);
        }
        if bounded.unified_host_ram.is_some() {
            bounded.unified_host_ram = None;
            bounded.own_host_credit = 0;
        }
        bounded
    }

    /// Operating cushion withheld by [`Self::for_streamable_resident`] when a
    /// streamable MoE falls back from elastic `WholeForm::Bank` to inelastic
    /// `WholeForm::Resident` (`dev_bank_cache == 0`).
    pub fn streamable_resident_cushion_bytes(&self) -> u64 {
        streamable_resident_cushion(self.device.capacity, self.reclaim_band)
    }

    /// Budget for deciding whether a streamable MoE should lock all experts
    /// permanently as inelastic `WholeForm::Resident` (`dev_bank_cache == 0`,
    /// zero elastic shrink capacity) instead of streaming (`PlanForm::Streamed`).
    ///
    /// Builds on [`Self::for_streamable_whole`] and withholds
    /// [`Self::streamable_resident_cushion_bytes`] from `device.available` and
    /// `device.capacity` so a streamable MoE that misses elastic
    /// `WholeForm::Bank` never locks into inelastic `WholeForm::Resident` with
    /// `<1%` margin and crashes with `FloorShort` on Request 1 at the first OS
    /// RAM jitter or `dev_guarantee` spike, while models with ample headroom
    /// still choose `WholeForm::Resident` cleanly.
    pub fn for_streamable_resident(&self) -> Self {
        let mut bounded = self.for_streamable_whole();
        let cushion = streamable_resident_cushion(bounded.device.capacity, self.reclaim_band);
        bounded.device.available = bounded.device.available.saturating_sub(cushion);
        bounded.device.capacity = bounded.device.capacity.saturating_sub(cushion);
        // Never admit inelastic `WholeForm::Resident` via startup-only fallback
        // above live headroom minus the cushion on a streamable MoE: elastic
        // `PlanForm::Streamed` can hold nearly all experts with full
        // `FloorShort` immunity instead of locking in with zero shrink room.
        bounded.allows_startup_fallback = false;
        bounded
    }

    /// Budget for sizing elastic expert-bank slots above the mandatory bank
    /// floor (`settle_bank_at` and `fit_bank_slots_at_paths`), bounding
    /// `device.available` by the discrete elastic-bank ceiling
    /// (`bank_device_available`: `DiscreteCacheReservePolicy::safe_occupancy`
    /// on static/status budgets and `Estimate::import_room()` on live ledgers)
    /// while leaving resident and bank-floor admissibility against full
    /// `self.device.available` untouched.
    pub fn for_elastic_bank(&self) -> Self {
        let mut bounded = *self;
        if let Some(bank_avail) = self.bank_device_available {
            bounded.device.available = bounded.device.available.min(bank_avail);
        }
        bounded
    }

    /// Elastic-bank-only VRAM reserve withheld by [`Self::for_elastic_bank`]
    /// (`device.available - for_elastic_bank().device.available`).
    pub fn elastic_bank_reserve_bytes(&self) -> u64 {
        self.device
            .available
            .saturating_sub(self.for_elastic_bank().device.available)
    }

    /// Full per-store fit of `charge` against this budget via the single
    /// [`AssessmentMemoryCharge::store_demands`] decomposition.
    pub fn fit(
        &self,
        topology: &DeviceTopology,
        executor: &Executor,
        charge: &AssessmentMemoryCharge,
    ) -> Result<AssessmentFit, PlanError> {
        let demands = charge
            .store_demands(topology, executor)
            .map_err(PlanError::ResourcePlanning)?;
        self.fit_assessment_demands(topology, executor, charge, demands)
    }

    /// Full per-store fit of a whole-resident `charge` (including serving-only
    /// elastic `idle_class_demand` at `charge.held_pass`, even at `places == 1`)
    /// against this budget via [`AssessmentMemoryCharge::resident_store_demands`].
    pub fn fit_resident(
        &self,
        topology: &DeviceTopology,
        executor: &Executor,
        charge: &AssessmentMemoryCharge,
    ) -> Result<AssessmentFit, PlanError> {
        let demands = charge
            .resident_store_demands(topology, executor, true)
            .map_err(PlanError::ResourcePlanning)?;
        self.fit_assessment_demands(topology, executor, charge, demands)
    }

    fn fit_assessment_demands(
        &self,
        topology: &DeviceTopology,
        executor: &Executor,
        charge: &AssessmentMemoryCharge,
        demands: StoreDemands,
    ) -> Result<AssessmentFit, PlanError> {
        let budget = self.credited_for(charge);
        let domain_fit = |budget: StoreBudget, store: StoreId, required: u64| -> Result<DomainFit, PlanError> {
            let remaining_bytes = if required <= budget.available {
                i64::try_from(budget.available - required)
                    .map_err(|_| PlanError::Arithmetic("fit remainder exceeds i64"))?
            } else {
                -i64::try_from(required - budget.available)
                    .map_err(|_| PlanError::Arithmetic("fit deficit exceeds i64"))?
            };
            Ok(DomainFit {
                role: budget.role,
                domain: store,
                capacity_bytes: budget.available,
                required_bytes: required,
                remaining_bytes,
            })
        };
        let host_ram = topology.host_ram().id();
        let domains = match demands {
            StoreDemands::Unified { device, host } => {
                let store = budget.device.store.unwrap_or(host_ram);
                let total = device.saturating_add(host);
                match (budget.unified_host_ram, budget.unified_os_ram) {
                    (Some(ram), _) => {
                        let wired_margin = i128::from(budget.device.available) - i128::from(device);
                        let ram_margin = i128::from(ram.available) - i128::from(total);
                        if wired_margin <= ram_margin {
                            vec![domain_fit(budget.device, store, device)?]
                        } else {
                            vec![domain_fit(ram, store, total)?]
                        }
                    }
                    (None, Some(os)) => {
                        let total_margin = i128::from(budget.device.available) - i128::from(total);
                        let os_margin = i128::from(os.available) - i128::from(host);
                        if os_margin < 0 && os_margin < total_margin {
                            vec![domain_fit(
                                StoreBudget {
                                    role: DomainRole::Allocation,
                                    ..os
                                },
                                host_ram,
                                host,
                            )?]
                        } else {
                            vec![domain_fit(budget.device, store, total)?]
                        }
                    }
                    (None, None) => vec![domain_fit(budget.device, store, total)?],
                }
            }
            StoreDemands::Split { device, host } => {
                let device_store = match budget.device.store {
                    Some(store) => store,
                    None => executor
                        .paths(Contract::DeviceOnly)
                        .first()
                        .and_then(|id| topology.access_path(*id))
                        .map(|path| path.store())
                        .ok_or_else(|| {
                            PlanError::ResourcePlanning("executor has no device storage path".into())
                        })?,
                };
                let mut domains = vec![domain_fit(budget.device, device_store, device)?];
                if let Some(host_budget) = budget.host {
                    let host_store = host_budget.store.unwrap_or(host_ram);
                    domains.push(domain_fit(host_budget, host_store, host)?);
                }
                domains
            }
        };
        let mut verdict = domains
            .iter()
            .filter_map(|domain| {
                Some((
                    domain.domain,
                    NonZeroU64::new(domain.remaining_bytes.min(0).unsigned_abs())?,
                ))
            })
            .max_by_key(|&(_, deficit_bytes)| deficit_bytes)
            .map_or(AssessmentFitVerdict::Fits, |(limiting, deficit_bytes)| {
                AssessmentFitVerdict::DoesNotFit {
                    limiting,
                    deficit_bytes,
                }
            });
        if let Some(alloc_deficit) = self.single_allocation_shortfall(charge) {
            let device_store = domains[0].domain;
            let replace = match verdict {
                AssessmentFitVerdict::Fits => true,
                AssessmentFitVerdict::DoesNotFit { deficit_bytes, .. } => {
                    alloc_deficit > deficit_bytes
                }
            };
            if replace {
                verdict = AssessmentFitVerdict::DoesNotFit {
                    limiting: device_store,
                    deficit_bytes: alloc_deficit,
                };
            }
        }
        Ok(AssessmentFit { verdict, domains })
    }

    /// Bytes left in the device allocation store beside `draft`'s mandatory
    /// part (`mandatory`).
    pub fn room(
        &self,
        draft: &ExecutionPlanDraft,
        mandatory: &AssessmentMemoryCharge,
    ) -> Result<u64, PlanError> {
        let budget = self.credited_for(mandatory);
        let demands = mandatory
            .store_demands(draft.device().topology(), draft.device().executor())
            .map_err(PlanError::ResourcePlanning)?;
        Ok(match demands {
            StoreDemands::Unified { device, host } => match budget.unified_host_ram {
                Some(ram) => budget
                    .device
                    .available
                    .saturating_sub(device)
                    .min(ram.available.saturating_sub(device.saturating_add(host))),
                None => budget.device.available.saturating_sub(device.saturating_add(host)),
            },
            StoreDemands::Split { device, .. } => budget.device.available.saturating_sub(device),
        })
    }

    /// Whether live available headroom is strictly below structural capacity
    /// on any store (`MemoryBudget::stable` always has `available == capacity`).
    pub fn live_below_capacity(&self) -> bool {
        self.device.available < self.device.capacity
            || self.host.is_some_and(|h| h.available < h.capacity)
            || self.unified_host_ram.is_some_and(|h| h.available < h.capacity)
            || self.unified_os_ram.is_some_and(|h| h.available < h.capacity)
    }

    /// Shortfall in bytes when a single device allocation in `charge` exceeds
    /// `self.max_allocation_bytes`, or `None` when every single allocation fits.
    pub(crate) fn single_allocation_shortfall(
        &self,
        charge: &AssessmentMemoryCharge,
    ) -> Option<NonZeroU64> {
        NonZeroU64::new(
            charge
                .largest_single_allocation_bytes
                .saturating_sub(self.max_allocation_bytes),
        )
    }

    fn with_single_allocation_cap(
        &self,
        mut fit: WholeFit,
        charge: &AssessmentMemoryCharge,
    ) -> WholeFit {
        let Some(alloc_short) = self.single_allocation_shortfall(charge) else {
            return fit;
        };
        if fit.short.is_none_or(|existing| alloc_short > existing) {
            fit.short = Some(alloc_short);
            fit.limiting = Some(DomainRole::Allocation);
            fit.limiting_required = charge.largest_single_allocation_bytes;
            fit.limiting_available = self.max_allocation_bytes;
            fit.single_allocation_short = true;
        }
        fit
    }

    /// Whether `charge`'s full served-context workload fits every store's
    /// structural `capacity` and the device's `max_allocation_bytes` ceiling,
    /// independently of momentary live headroom.
    pub fn fits_capacity(
        &self,
        draft: &ExecutionPlanDraft,
        charge: &AssessmentMemoryCharge,
    ) -> Result<bool, PlanError> {
        if charge.largest_single_allocation_bytes > self.max_allocation_bytes {
            return Ok(false);
        }
        let demands = charge
            .store_demands(draft.device().topology(), draft.device().executor())
            .map_err(PlanError::ResourcePlanning)?;
        Ok(self.fits_demands_capacity(demands))
    }

    /// Whether a whole-resident plan's structural demand (including serving-only
    /// `idle_class_demand` under actual store contracts, even at `places == 1`
    /// when a 1-place elastic prefill arena exceeds the shared startup arena,
    /// maxed against qualification/loading peaks) fits every store's structural
    /// `capacity` and the device's `max_allocation_bytes` ceiling.
    pub fn fits_resident_capacity(
        &self,
        draft: &ExecutionPlanDraft,
        charge: &AssessmentMemoryCharge,
        _places: u64,
    ) -> Result<bool, PlanError> {
        if charge.largest_single_allocation_bytes > self.max_allocation_bytes {
            return Ok(false);
        }
        let demands = charge
            .resident_store_demands(draft.device().topology(), draft.device().executor(), true)
            .map_err(PlanError::ResourcePlanning)?;
        Ok(self.fits_demands_capacity(demands))
    }

    fn fits_demands_capacity(&self, demands: StoreDemands) -> bool {
        match demands {
            StoreDemands::Unified { device, host } => match (self.unified_host_ram, self.unified_os_ram) {
                (Some(ram), _) => {
                    device <= self.device.capacity
                        && device.saturating_add(host) <= ram.capacity
                }
                (None, Some(os)) => {
                    device.saturating_add(host) <= self.device.capacity && host <= os.capacity
                }
                (None, None) => device.saturating_add(host) <= self.device.capacity,
            },
            StoreDemands::Split { device, host } => {
                device <= self.device.capacity && self.host.is_none_or(|h| host <= h.capacity)
            }
        }
    }

    /// Fit of `draft` charged `charge` as a whole plan against this budget.
    pub fn fit_whole(
        &self,
        draft: &ExecutionPlanDraft,
        charge: &AssessmentMemoryCharge,
    ) -> Result<WholeFit, PlanError> {
        let demands = charge
            .store_demands(draft.device().topology(), draft.device().executor())
            .map_err(PlanError::ResourcePlanning)?;
        Ok(self.with_single_allocation_cap(self.credited_for(charge).fit_demands(demands), charge))
    }

    /// Fit of a whole-resident plan against this budget using
    /// [`AssessmentMemoryCharge::resident_store_demands`] (pricing
    /// `max(qualification, loading, serving + idle)` per store, including any
    /// 1-place elastic prefill arena beyond the shared startup arena).
    pub fn fit_whole_resident(
        &self,
        draft: &ExecutionPlanDraft,
        charge: &AssessmentMemoryCharge,
        _places: u64,
    ) -> Result<WholeFit, PlanError> {
        let demands = charge
            .resident_store_demands(draft.device().topology(), draft.device().executor(), true)
            .map_err(PlanError::ResourcePlanning)?;
        Ok(self.with_single_allocation_cap(self.credited_for(charge).fit_demands(demands), charge))
    }

    /// Fit of `draft`'s actual startup peak (`AssessmentMemoryCharge::startup_store_demands`,
    /// excluding elastic KV history allocated on demand after load) against
    /// this budget's live available headroom.
    pub fn fit_startup(
        &self,
        draft: &ExecutionPlanDraft,
        charge: &AssessmentMemoryCharge,
    ) -> Result<WholeFit, PlanError> {
        let demands = charge
            .startup_store_demands(draft.device().topology(), draft.device().executor())
            .map_err(PlanError::ResourcePlanning)?;
        Ok(self.with_single_allocation_cap(self.credited_for(charge).fit_demands(demands), charge))
    }

    pub(crate) fn fit_demands(&self, demands: StoreDemands) -> WholeFit {
        let device_avail = self.device.available;
        match demands {
            StoreDemands::Unified { device, host } => {
                let total = device.saturating_add(host);
                match (self.unified_host_ram, self.unified_os_ram) {
                    (Some(ram), _) => {
                        let wired_short = device.saturating_sub(device_avail);
                        let ram_short = total.saturating_sub(ram.available);
                        if wired_short >= ram_short {
                            let short = NonZeroU64::new(wired_short);
                            WholeFit {
                                available: device_avail,
                                needed: device,
                                short,
                                limiting: short.map(|_| DomainRole::Allocation),
                                limiting_required: device,
                                limiting_available: device_avail,
                                single_allocation_short: false,
                            }
                        } else {
                            let short = NonZeroU64::new(ram_short);
                            WholeFit {
                                available: ram.available,
                                needed: total,
                                short,
                                limiting: short.map(|_| DomainRole::Allocation),
                                limiting_required: total,
                                limiting_available: ram.available,
                                single_allocation_short: false,
                            }
                        }
                    }
                    (None, Some(os)) => {
                        let total_short = total.saturating_sub(device_avail);
                        let os_short = host.saturating_sub(os.available);
                        if total_short >= os_short {
                            let short = NonZeroU64::new(total_short);
                            WholeFit {
                                available: device_avail,
                                needed: total,
                                short,
                                limiting: short.map(|_| DomainRole::Allocation),
                                limiting_required: total,
                                limiting_available: device_avail,
                                single_allocation_short: false,
                            }
                        } else {
                            let short = NonZeroU64::new(os_short);
                            WholeFit {
                                available: device_avail,
                                needed: total,
                                short,
                                limiting: short.map(|_| DomainRole::Staging),
                                limiting_required: host,
                                limiting_available: os.available,
                                single_allocation_short: false,
                            }
                        }
                    }
                    (None, None) => {
                        let short = NonZeroU64::new(total.saturating_sub(device_avail));
                        WholeFit {
                            available: device_avail,
                            needed: total,
                            short,
                            limiting: short.map(|_| DomainRole::Allocation),
                            limiting_required: total,
                            limiting_available: device_avail,
                            single_allocation_short: false,
                        }
                    }
                }
            }
            StoreDemands::Split { device, host } => {
                let device_short = device.saturating_sub(device_avail);
                let (host_avail, host_short) = match self.host {
                    Some(h) => (h.available, host.saturating_sub(h.available)),
                    None => (u64::MAX, 0),
                };
                if device_short >= host_short {
                    let short = NonZeroU64::new(device_short);
                    WholeFit {
                        available: device_avail,
                        needed: device,
                        short,
                        limiting: short.map(|_| DomainRole::Allocation),
                        limiting_required: device,
                        limiting_available: device_avail,
                        single_allocation_short: false,
                    }
                } else {
                    let short = NonZeroU64::new(host_short);
                    WholeFit {
                        available: device_avail,
                        needed: device,
                        short,
                        limiting: short.map(|_| DomainRole::Staging),
                        limiting_required: host,
                        limiting_available: host_avail,
                        single_allocation_short: false,
                    }
                }
            }
        }
    }

    /// `(available, required)` in host RAM beside `charge`'s host store demand
    /// plus `growth` bytes, or `None` on unified stores.
    fn host_available_and_required(
        &self,
        draft: &ExecutionPlanDraft,
        charge: &AssessmentMemoryCharge,
        growth: u64,
    ) -> Result<Option<(u64, u64)>, PlanError> {
        let Some(host) = self.host else {
            return Ok(None);
        };
        let host_demand = charge
            .store_demands(draft.device().topology(), draft.device().executor())
            .map_err(PlanError::ResourcePlanning)?
            .host_store_bytes()
            .expect("invariant violated: a linked host tier requires split device and host stores");
        let required = host_demand
            .checked_add(growth)
            .ok_or(PlanError::Arithmetic("a load's host charge overflows"))?;
        Ok(Some((host.available, required)))
    }

    /// Host RAM left beside `charge`'s host store demand plus `growth` bytes
    /// (for sizing a linked host tier): negative where it does not fit.
    pub fn host_left(
        &self,
        draft: &ExecutionPlanDraft,
        charge: &AssessmentMemoryCharge,
        growth: u64,
    ) -> Result<i64, PlanError> {
        let Some((available, required)) = self.host_available_and_required(draft, charge, growth)? else {
            return Ok(i64::MAX);
        };
        i64::try_from(available)
            .and_then(|room| i64::try_from(required).map(|demand| room - demand))
            .map_err(|_| PlanError::Arithmetic("a host tier's room exceeds i64"))
    }

    /// Host-RAM shortfall beside `charge`'s host store demand plus `growth`
    /// bytes: `Some((required, available, deficit_bytes))` when `required`
    /// exceeds `host.available`, or `None` when it fits (or on unified stores).
    pub fn host_shortfall(
        &self,
        draft: &ExecutionPlanDraft,
        charge: &AssessmentMemoryCharge,
        growth: u64,
    ) -> Result<Option<(u64, u64, NonZeroU64)>, PlanError> {
        let Some((available, required)) = self.host_available_and_required(draft, charge, growth)? else {
            return Ok(None);
        };
        Ok(NonZeroU64::new(required.saturating_sub(available))
            .map(|deficit| (required, available, deficit)))
    }
}

/// Multi-device memory budget across `P >= 1` device allocation stores plus
/// optional shared host RAM / unified host RAM budgets.
///
/// For `P == 1`, [`MeshBudget::single`] carries the exact same `StoreBudget`s
/// as [`MemoryBudget`] with zero semantic divergence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshBudget {
    /// Per-rank device allocation store budgets (`len >= 1`).
    pub devices: Vec<StoreBudget>,
    /// Shared host RAM staging store on split (discrete GPU) topologies;
    /// `None` on unified memory.
    pub host: Option<StoreBudget>,
    /// Physical host RAM budget on unified Metal where `devices[0]` is bounded
    /// by the wired GPU working-set ceiling.
    pub unified_host_ram: Option<StoreBudget>,
    /// OS-managed host RAM budget on asymmetric BIOS-split unwired unified GPUs.
    pub unified_os_ram: Option<StoreBudget>,
    /// Live immediate-supply wired headroom on unified Metal (`P == 1` only).
    wired_immediate_available: Option<u64>,
    /// Per-rank elastic-bank device ceiling (`len == devices.len()`).
    bank_device_available: Vec<Option<u64>>,
    /// Own untracked host footprint credit (shared across all `P >= 1` ranks in the process).
    own_host_credit: u64,
    /// Whether `prepare_programs` has completed for this process (`P >= 1`).
    programs_prepared: bool,
    /// Whether `place_whole_streamable` may use startup-only resident fallback.
    allows_startup_fallback: bool,
    reclaim_band: Vec<u64>,
    /// Per-rank maximum single device allocation bytes (`len == devices.len()`).
    pub max_allocation_bytes: Vec<u64>,
}

impl MeshBudget {
    /// Construct the `P == 1` degenerate mesh budget from a single-device
    /// [`MemoryBudget`].
    pub fn single(budget: MemoryBudget) -> Self {
        Self {
            devices: vec![budget.device],
            host: budget.host,
            unified_host_ram: budget.unified_host_ram,
            unified_os_ram: budget.unified_os_ram,
            wired_immediate_available: budget.wired_immediate_available,
            bank_device_available: vec![budget.bank_device_available],
            own_host_credit: budget.own_host_credit,
            programs_prepared: budget.programs_prepared,
            allows_startup_fallback: budget.allows_startup_fallback,
            reclaim_band: vec![budget.reclaim_band],
            max_allocation_bytes: vec![budget.max_allocation_bytes],
        }
    }

    /// Construct a `P >= 1` mesh budget from per-rank [`MemoryBudget`]s.
    ///
    /// Discrete ranks share one physical host RAM store; its effective
    /// available headroom is the minimum across discrete ranks.
    pub fn from_budgets(budgets: Vec<MemoryBudget>) -> Result<Self, PlanError> {
        if budgets.is_empty() {
            return Err(PlanError::ResourcePlanning(
                "mesh budget requires at least one device".into(),
            ));
        }
        let devices = budgets.iter().map(|b| b.device).collect();
        let bank_device_available = budgets.iter().map(|b| b.bank_device_available).collect();
        let reclaim_band = budgets.iter().map(|b| b.reclaim_band).collect();
        let max_allocation_bytes = budgets.iter().map(|b| b.max_allocation_bytes).collect();
        let host = budgets.iter().filter_map(|b| b.host).reduce(|a, b| StoreBudget {
            store: a.store.or(b.store),
            role: a.role,
            capacity: a.capacity.min(b.capacity),
            available: a.available.min(b.available),
        });
        let unified_host_ram = if budgets.len() == 1 {
            budgets[0].unified_host_ram
        } else {
            None
        };
        let unified_os_ram = if budgets.len() == 1 {
            budgets[0].unified_os_ram
        } else {
            None
        };
        let wired_immediate_available = if budgets.len() == 1 {
            budgets[0].wired_immediate_available
        } else {
            None
        };
        let own_host_credit = budgets
            .iter()
            .map(|b| b.own_host_credit)
            .max()
            .unwrap_or(0);
        let programs_prepared = budgets.iter().any(|b| b.programs_prepared);
        let allows_startup_fallback = budgets.len() == 1 && budgets[0].allows_startup_fallback;
        Ok(Self {
            devices,
            host,
            unified_host_ram,
            unified_os_ram,
            wired_immediate_available,
            bank_device_available,
            own_host_credit,
            programs_prepared,
            allows_startup_fallback,
            reclaim_band,
            max_allocation_bytes,
        })
    }

    /// Synthetic mesh budget with fixed per-rank device capacities (and
    /// optional shared host RAM), for unit tests.
    pub fn fixed(devices: Vec<u64>, host: Option<u64>) -> Result<Self, PlanError> {
        if devices.is_empty() {
            return Err(PlanError::ResourcePlanning(
                "mesh budget requires at least one device".into(),
            ));
        }
        let bank_device_available = vec![None; devices.len()];
        let reclaim_band = vec![0; devices.len()];
        let max_allocation_bytes = devices.clone();
        Ok(Self {
            devices: devices
                .into_iter()
                .map(|bytes| StoreBudget {
                    store: None,
                    role: DomainRole::Allocation,
                    capacity: bytes,
                    available: bytes,
                })
                .collect(),
            host: host.map(|bytes| StoreBudget {
                store: None,
                role: DomainRole::Staging,
                capacity: bytes,
                available: bytes,
            }),
            unified_host_ram: None,
            unified_os_ram: None,
            wired_immediate_available: None,
            bank_device_available,
            own_host_credit: 0,
            programs_prepared: false,
            allows_startup_fallback: host.is_none(),
            reclaim_band,
            max_allocation_bytes,
        })
    }

    /// Number of devices (`P >= 1`).
    pub fn rank_count(&self) -> usize {
        self.devices.len()
    }

    /// True iff `P == 1`.
    pub fn is_single(&self) -> bool {
        self.devices.len() == 1
    }

    /// Rank 0's [`MemoryBudget`].
    pub fn primary(&self) -> MemoryBudget {
        self.rank_budget(0)
            .expect("invariant violated: MeshBudget is non-empty")
    }

    /// Credit the worker process's already-resident untracked host footprint
    /// across all `P >= 1` ranks sharing `HostRam` (mirroring
    /// [`MemoryBudget::credit_own_host_footprint`]).
    pub fn credit_own_host_footprint(mut self, own_untracked: u64) -> Self {
        self.own_host_credit = own_untracked;
        self
    }

    /// [`Self::credit_own_host_footprint`] after `prepare_programs` has
    /// completed (mirroring [`MemoryBudget::credit_prepared_host_footprint`]).
    pub fn credit_prepared_host_footprint(mut self, own_untracked: u64) -> Self {
        self.programs_prepared = true;
        self.credit_own_host_footprint(own_untracked)
    }

    /// Per-rank elastic-bank VRAM reserve (`rank_budget(rank).elastic_bank_reserve_bytes()`).
    pub fn rank_elastic_bank_reserve_bytes(&self, rank: usize) -> u64 {
        self.rank_budget(rank)
            .map_or(0, |b| b.elastic_bank_reserve_bytes())
    }

    /// Per-rank [`MemoryBudget`] for `rank`, sharing the mesh's host budget
    /// and process-wide `own_host_credit` / `programs_prepared` uniformly for
    /// all `P >= 1`.
    pub fn rank_budget(&self, rank: usize) -> Option<MemoryBudget> {
        let device = *self.devices.get(rank)?;
        let max_allocation_bytes = self
            .max_allocation_bytes
            .get(rank)
            .copied()
            .unwrap_or(device.capacity);
        Some(MemoryBudget {
            device,
            host: self.host,
            unified_host_ram: (self.devices.len() == 1)
                .then_some(self.unified_host_ram)
                .flatten(),
            unified_os_ram: (self.devices.len() == 1)
                .then_some(self.unified_os_ram)
                .flatten(),
            wired_immediate_available: (self.devices.len() == 1)
                .then_some(self.wired_immediate_available)
                .flatten(),
            bank_device_available: self.bank_device_available.get(rank).copied().flatten(),
            own_host_credit: self.own_host_credit,
            programs_prepared: self.programs_prepared,
            allows_startup_fallback: self.allows_startup_fallback,
            reclaim_band: self.reclaim_band.get(rank).copied().unwrap_or(0),
            max_allocation_bytes,
        })
    }

    /// Combined structural device capacity across all ranks.
    pub fn total_device_capacity(&self) -> u64 {
        self.devices
            .iter()
            .fold(0u64, |acc, d| acc.saturating_add(d.capacity))
    }

    /// Combined available device headroom across all ranks.
    pub fn total_device_available(&self) -> u64 {
        self.devices
            .iter()
            .fold(0u64, |acc, d| acc.saturating_add(d.available))
    }

    /// Check whether per-rank device demands and shared host demand fit every
    /// rank's available budget simultaneously.
    pub fn fits_per_rank(
        &self,
        per_rank_device_bytes: &[u64],
        shared_host_bytes: u64,
    ) -> Result<bool, PlanError> {
        if per_rank_device_bytes.len() != self.devices.len() {
            return Err(PlanError::ResourcePlanning(format!(
                "mesh budget rank count mismatch: expected {}, got {}",
                self.devices.len(),
                per_rank_device_bytes.len()
            )));
        }
        for (budget, &needed) in self.devices.iter().zip(per_rank_device_bytes) {
            if needed > budget.available {
                return Ok(false);
            }
        }
        if let Some(host) = self.host {
            if shared_host_bytes > host.available {
                return Ok(false);
            }
        } else if let Some(ram) = self.unified_host_ram {
            if per_rank_device_bytes[0].saturating_add(shared_host_bytes) > ram.available {
                return Ok(false);
            }
        } else if let Some(os) = self.unified_os_ram {
            if shared_host_bytes > os.available {
                return Ok(false);
            }
        }
        Ok(true)
    }
}
