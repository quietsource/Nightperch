//! What a store can give the process and where others' working set lies
//! (design §4.2, §4.3).
//!
//! - **One reading per store** ([`Reading`]): the store's total, its supply
//!   (`free_beyond_target + clean_cache + cold_reclaimable`: bytes the OS
//!   gives without writing anyone's dirty data), on unified Metal its wired
//!   ceiling, on host RAM its paging signals, and the store's lag. Built
//!   from one host sample ([`seismic::HostSample`], which panics naming any
//!   figure it cannot read) or from one device grant. A figure that is not
//!   one (supply past the total) is an invariant violation naming it.
//! - **Supply is attributed** by the journal (`memory::journal`): what the
//!   store may let the process hold is what the sample shows of it beside
//!   the sample's supply, so the process's own release is never new supply
//!   and its own growth never taken twice.
//! - **The boundary** ([`Boundary`]): prevents breaking other apps (sustained
//!   active thrashing under scarcity and OS memory pressure) while allowing
//!   normal OS compression and lazy background page wakeups.
//!   - Others' harm only: the machine's pages in less the process's own,
//!     counted together in one snapshot ([`seismic::Harm`]), judged on the
//!     counters' own clock ([`seismic::Counted`]) and only over spans of at
//!     least the counters' lag, so a share of the process's own that a fold
//!     shows late (Linux memcg's flush) is never read as others'. Where the
//!     OS counts no share of the process's, harm cannot be judged: growth
//!     is bounded by supply and OS pressure there.
//!   - Normal OS compression is not contention: occasional or modest lazy
//!     decompressions/refaults, refaults while immediate free + clean cache
//!     exceeds the host scarcity cushion, and decompressions during exogenous
//!     memory releases (`free` or `room` jumping) set no cap and trigger no
//!     shrink.
//!   - Sustained thrashing under scarcity (`rate >= THRASH_RATE_BPS` across
//!     consecutive judged spans spanning at least `THRASH_CONFIRM_WINDOW`
//!     while immediate free + clean cache sits at or below the scarcity
//!     cushion and others are not freeing memory):
//!     - During an open growth step (`allocated > last.allocated` within
//!       `lag`), marks B at the holding before the step began (`step.from`).
//!     - Outside a growth step, lowers B by the sustained thrash excess, once
//!       per confirmed streak, tightening an existing cap in place without
//!       snapping down to lower held bytes.
//!   - Regrowth past B never clears B to `None` across an unverified cold
//!     overhang:
//!     - Exogenous free release (`held + free` rising above `cap.anchor` by
//!       `min_gain`, invariant under our own shrinks since `-Δheld + Δfree == 0`
//!       and immune to inactive `cold` page re-aging) raises B by that exact
//!       gain, clearing B to `None` only when no unverified cold overhang sits
//!       above the raised ceiling.
//!     - On judged OSes, sustained uninterrupted calm (`CALM_PROBE_BASE` with
//!       exponential backoff per consecutive wall strike) raises B by one
//!       bounded probe increment, never jumping straight to `None`.
//!   - Each OS pressure event (`seismic::PressureEvents`) while pressure is
//!     above `Normal` lowers B by one block (`unit`) per event; if pressure
//!     persists silently under immediate scarcity (`free <= scarcity_threshold`)
//!     without new edge events, `Critical` steps B down every `250 ms` on every
//!     OS, while standing `Warn` steps down every `1 s` only when the OS reports
//!     no harm counters (level-triggered OSes such as Windows
//!     `LowMemoryResourceNotification`). On macOS and judged Linux, standing
//!     `Warn` with `events == 0` never drains cache on its own. B never falls
//!     below committed memory.

use std::time::{Duration, Instant};

/// Derive the sustained paging thrash threshold (bytes/s) from measured
/// volume bandwidth (`volume_bps`): 2% of sustained volume throughput (on a
/// 3.2 GB/s NVMe this is ~64 MB/s; scales proportionally on faster Gen5 NVMe
/// or slower SATA/USB storage). When no volume rate is supplied, falls back
/// to the 64 MiB/s byte-rate floor (independent of OS page granularity so
/// 16 KiB Apple Silicon pages do not inflate the threshold 4x).
fn thrash_rate_bps(volume_bps: Option<f64>, _page_bytes: u64) -> f64 {
    match volume_bps {
        Some(bps) if bps.is_finite() && bps > 0.0 => bps * 0.02,
        _ => (64 * (1 << 20)) as f64,
    }
}

/// Derive the exogenous relief tolerance (bytes) directly from the pool
/// granule `unit` and scarcity band `threshold`: an exogenous memory release
/// must exceed at least one pool granule (or `threshold / 8`).
fn exogenous_relief_tolerance(unit: u64, threshold: u64) -> u64 {
    unit.max(threshold / 8)
}

/// Derive the calm-probe increment (bytes) directly from the pool granule
/// `unit` and scarcity band `threshold`, bounded within `[unit, threshold.max(unit)]`.
fn calm_probe_bytes(unit: u64, threshold: u64) -> u64 {
    unit.max(threshold / 2).min(threshold.max(unit))
}

/// Derive the base uninterrupted calm dwell before probing a standing `Harm`
/// cap upward from the OS counter lag (`lag`), scaling proportionally with
/// counter lag (at least `30 * THRASH_CONFIRM_WINDOW`).
fn calm_probe_base(lag: Duration) -> Duration {
    lag.max(THRASH_CONFIRM_WINDOW).saturating_mul(30)
}

/// Minimum elapsed time across consecutive thrashing spans (>= 2 spans) before
/// confirming contention so a single tab switch or process exit never locks `cap`.
const THRASH_CONFIRM_WINDOW: Duration = Duration::from_secs(1);

/// Dwell intervals before a standing OS pressure level with no edge events
/// steps `cap` down by one block (`unit`).
const STANDING_WARN_DWELL: Duration = Duration::from_secs(1);
const STANDING_CRITICAL_DWELL: Duration = Duration::from_millis(250);

/// Maximum exponential-backoff shift (`2^4 = 16x`) across consecutive probe strikes.
const CALM_PROBE_MAX_SHIFT: u32 = 4;

pub use super::headroom::DiscreteCacheReservePolicy;
#[cfg(any(target_os = "windows", test))]
pub(crate) use super::headroom::windows_uma_bank_reserve;
pub(crate) use super::headroom::{
    discrete_cuda_elastic_headroom, discrete_device_cache_reserve, scarcity_threshold,
    unified_gpu_bank_reserve, wddm_local_cache_reserve,
};

/// One store's figures at one sample: the ledger's one OS input
/// ([`super::ledger::Ledger::read`]). Fields are private: `supply ≤ total`
/// holds by construction.
#[derive(Clone, Copy, Debug)]
pub struct Reading {
    total: u64,
    /// OS-unmanaged device-dedicated bytes folded into `total` via
    /// [`Self::with_dedicated`] / [`Self::with_dedicated_free`] (e.g. Windows
    /// DXGI BIOS/VGM carve-out on AMD/Intel APUs); `0` everywhere else.
    dedicated: u64,
    /// Unallocated portion of [`Self::dedicated`] folded into
    /// `supply.free_beyond_target` (bounded by live device-local Vulkan heap
    /// headroom and OS virtual commit headroom so already-allocated,
    /// `dwm.exe`-occupied, or commit-unbacked dedicated VRAM is never
    /// double-counted as free supply).
    dedicated_free: u64,
    /// Immediate non-swapping OS-managed host RAM supply (`free_beyond_target
    /// + clean_cache`) captured BEFORE [`Self::with_dedicated_free`] folds in
    /// OS-unmanaged BIOS-dedicated VRAM; `0` on non-host device stores.
    os_immediate_supply: i64,
    /// Remaining OS virtual commit headroom (`HostSample::commit_headroom`) on
    /// platforms where GPU allocations consume host virtual commit 1:1
    /// (Windows WDDM); `None` on Linux/macOS and non-host device stores.
    commit_headroom: Option<u64>,
    supply: seismic::Supply,
    /// The OS's active reclaim band above the floor already subtracted from
    /// `supply.free_beyond_target` (`0` on non-host device stores).
    reclaim_band: u64,
    /// Elastic-cache-only headroom reserved below `budget()` on discrete device
    /// stores (CUDA primary-context and Vulkan ReBAR upload/driver headroom);
    /// `0` on host stores. Never subtracted from `budget()` or resident
    /// admission `room()`.
    cache_reserve: u64,
    /// Elastic VRAM cache reserve policy for discrete device stores
    /// (`Fixed`, `WddmLocal`, or `TtmSpill`).
    reserve_policy: DiscreteCacheReservePolicy,
    /// Whether this reading represents an unwired unified GPU host store
    /// (`Reading::host_limit` / `Reading::host_budget`), keeping
    /// `StoreReserveKind::UnwiredUnified` structural even when `reclaim_band == 0`
    /// without misclassifying `Reading::unified` (`DeviceGrant::Wired`) when
    /// `sample.wired` is absent (#492).
    unwired_uma: bool,
    /// A unified device's grant over host RAM (§4.3).
    grant: Option<HostGrant>,
    /// Largest single-heap admissible room reported by a multi-heap unified
    /// device grant (`Grant::max_block_left`), bounding runtime single-block
    /// incremental growth so `derived::derive` agrees with `device_bank_guard`
    /// under cross-heap fragmentation.
    max_block_left: Option<u64>,
    /// Host RAM's paging signals, where the store is host RAM.
    paging: Option<Paging>,
    /// The process's anonymous bytes the OS holds outside RAM, where the
    /// store is host RAM and the OS reports them
    /// ([`seismic::HostSample::own_reclaimed`]).
    own_reclaimed: Option<seismic::OwnReclaimed>,
    /// Hard ceiling on bytes PerchCore itself may hold in this store
    /// (`MemoryLimits::max_bytes`). Never shifts `used = total - supply`.
    user_cap: Option<u64>,
    lag: seismic::Lag,
}

/// What a unified device grants the process of host RAM, where a backend
/// or OS limit bounds it beside host RAM's supply (§4.3).
#[derive(Clone, Copy, Debug)]
pub(crate) enum HostGrant {
    /// macOS Metal's kernel wired ceiling and current wire count, optionally
    /// paired with the live working-set headroom reported by the device
    /// (`recommendedMaxWorkingSetSize - currentAllocatedSize`) so uncharged
    /// Metal resources (pipelines, command buffers, driver heaps) never hide
    /// from the wired ceiling.
    Wired { ceiling: Ceiling, left: Option<u64> },
    /// A static byte ceiling on device-accessible host RAM (unified CUDA's
    /// total or usable memory).
    Limit(u64),
    /// A Vulkan heap budget on host RAM: `left` bytes still granted beyond
    /// current heap usage, bounded by `capacity`.
    Budget { capacity: u64, left: u64 },
}

/// The system's wired ceiling and what is wired now, the process's
/// included, at the instant `wire_count` was sampled, together with the
/// OS-derived baseline execution reserve (`sample.reclaim_band`, i.e. macOS
/// `vm_page_background_target - free_target`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ceiling {
    pub(crate) limit: u64,
    pub(crate) wired: u64,
    pub(crate) reserve: u64,
    pub(crate) at: Instant,
}

impl Ceiling {
    /// OS-derived baseline execution headroom reserved below Metal's wired
    /// working-set ceiling (`sample.reclaim_band`, bounded by `limit`).
    /// During active execution, `Ledger` additionally tracks the live Metal
    /// driver/command-buffer delta (`currentAllocatedSize - Pool::allocated`)
    /// and takes the maximum of both without double-counting.
    pub(crate) fn execution_reserve(&self) -> u64 {
        self.reserve.min(self.limit)
    }
}

/// Host RAM's counters at a sample, as of when they show the machine
/// (`counted`): cumulative pages brought in, the machine's and the
/// process's own, of `page_bytes` each, where the OS counts the process's
/// share; others' cold anonymous bytes ([`others_cold`]); and the OS's
/// pressure level, where it reports one.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Paging {
    pub(crate) harm: Option<seismic::Harm>,
    pub(crate) page_bytes: u64,
    pub(crate) cold: u64,
    /// The process's own cold bytes, where the OS counts them: what the
    /// ledger leaves out of cold supply (`memory::ledger`).
    pub(crate) own_cold: Option<u64>,
    /// Physical RAM bytes currently freed by OS anonymous compression/swap-out
    /// (`seismic::HostSample::evicted_anon`).
    pub(crate) evicted_anon: u64,
    /// Bytes written to disk swap (`seismic::HostSample::swap_used`), excluding
    /// in-RAM macOS compressor segments.
    pub(crate) swap_used: u64,
    pub(crate) pressure: Option<seismic::PressureLevel>,
    pub(crate) counted: seismic::Counted,
}

impl Reading {
    /// Host RAM's reading from `sample`.
    ///
    /// # Panics
    /// Where the sample's supply exceeds its total: no reading.
    pub fn host(sample: &seismic::HostSample) -> Self {
        let supply = sample.supply.total();
        assert!(supply <= sample.total, "invariant violated: host RAM's supply reads {supply} of {} total", sample.total);
        let clean = i64::try_from(sample.supply.clean_cache).expect("a store's bytes fit i64");
        let os_immediate_supply = sample.supply.free_beyond_target.saturating_add(clean);
        Self {
            total: sample.total,
            dedicated: 0,
            dedicated_free: 0,
            os_immediate_supply,
            commit_headroom: sample.commit_headroom,
            supply: sample.supply,
            reclaim_band: sample.reclaim_band,
            cache_reserve: 0,
            reserve_policy: DiscreteCacheReservePolicy::Fixed,
            unwired_uma: false,
            grant: None,
            max_block_left: None,
            paging: Some(Paging {
                harm: sample.harm,
                page_bytes: sample.page_bytes,
                cold: others_cold(sample),
                own_cold: sample.cold.own,
                evicted_anon: sample.evicted_anon,
                swap_used: sample.swap_used,
                pressure: sample.pressure,
                counted: sample.counted,
            }),
            own_reclaimed: sample.own_reclaimed,
            user_cap: sample.user_cap,
            lag: sample.lag,
        }
    }

    /// Unified Metal's reading from `sample`: host RAM's, its grant bounded
    /// by `working_set`, the device's `recommendedMaxWorkingSetSize`. On
    /// Apple silicon the bound is the wired ceiling: the wired limit set
    /// ([`seismic::WiredLimit::Set`]) within `working_set`, or the OS's
    /// default, which `working_set` reports
    /// ([`seismic::WiredLimit::OsDefault`]). Where the GPU wires no host RAM
    /// (the sample has no wired figures: an Intel Mac's integrated GPU, no
    /// IOGPU stack), `working_set` alone bounds it, a static ceiling within
    /// host RAM's supply. Its release lag is the host's, none: a pool
    /// block's buffer is made purgeable-Empty before it is released, which
    /// discards its pages in that call, so the free shows at once.
    pub fn unified(sample: &seismic::HostSample, working_set: u64) -> Self {
        Self::unified_with_left(sample, working_set, None)
    }

    /// [`Self::unified`] with the live device working-set headroom `left`
    /// (`recommendedMaxWorkingSetSize - currentAllocatedSize`), when sampled
    /// from an opened Metal device.
    pub fn unified_with_left(sample: &seismic::HostSample, working_set: u64, left: Option<u64>) -> Self {
        let grant = match sample.wired {
            Some(wired) => {
                let limit = match wired.limit {
                    seismic::WiredLimit::OsDefault => working_set,
                    seismic::WiredLimit::Set(bytes) => bytes.min(working_set),
                };
                HostGrant::Wired {
                    ceiling: Ceiling {
                        limit,
                        wired: wired.wire_count,
                        reserve: sample.reclaim_band.min(limit),
                        at: wired.at,
                    },
                    left: left.map(|left| left.min(working_set)),
                }
            }
            None => match left {
                Some(left) => HostGrant::Budget { capacity: working_set, left: left.min(working_set) },
                None => HostGrant::Limit(working_set),
            },
        };
        Self { grant: Some(grant), ..Self::host(sample) }
    }

    /// Unified host RAM bounded by a static device ceiling `limit` (unified
    /// CUDA's total or usable memory on Linux or Windows).
    pub fn host_limit(sample: &seismic::HostSample, limit: u64) -> Self {
        let mut reading = Self { unwired_uma: true, grant: Some(HostGrant::Limit(limit)), ..Self::host(sample) };
        reading.cache_reserve = unified_gpu_bank_reserve(sample.reclaim_band, sample.page_bytes, sample.total);
        reading
    }

    /// Unified host RAM bounded by a Vulkan heap budget (`left` left of
    /// `capacity` after current heap usage, reconciled in step with the
    /// driver's own memory).
    ///
    /// # Panics
    /// Where the grant leaves more than `capacity`.
    pub fn host_budget(sample: &seismic::HostSample, capacity: u64, left: u64) -> Self {
        assert!(left <= capacity, "invariant violated: a host-memory device grant leaves {left} of its {capacity} bytes");
        let mut reading = Self { unwired_uma: true, grant: Some(HostGrant::Budget { capacity, left }), ..Self::host(sample) };
        reading.cache_reserve = unified_gpu_bank_reserve(sample.reclaim_band, sample.page_bytes, sample.total);
        reading
    }

    /// Add `dedicated` bytes of OS-unmanaged device-dedicated memory (e.g.
    /// Windows DXGI `DedicatedVideoMemory` on an integrated GPU whose placement
    /// spans `[DeviceMemory(dedicated), HostRam(beyond)]`) to this unified
    /// host reading's total, and fold only the unused portion into immediate
    /// free supply (`dedicated.min(left)` when bounded by a live
    /// [`HostGrant::Budget`], or `dedicated` when no live budget exists).
    pub fn with_dedicated(self, dedicated: u64) -> Self {
        let dedicated_free = match self.grant {
            Some(HostGrant::Budget { left, .. }) => dedicated.min(left),
            _ => dedicated,
        };
        self.with_dedicated_free(dedicated, dedicated_free)
    }

    /// Like [`Self::with_dedicated`], specifying the exact live unused portion
    /// `dedicated_free` (clamped to `dedicated`) of the OS-unmanaged dedicated
    /// carve-out (e.g. `dedicated.min(device_local_left)` on 2-heap Windows
    /// Vulkan APUs). Keeps `total = os_ram + dedicated` constant while adding
    /// only genuinely free dedicated VRAM to `supply.free_beyond_target`,
    /// bounded by `self.commit_headroom` on Windows WDDM (where every
    /// `vkAllocateMemory` / `cuMemAlloc` in BIOS-dedicated VRAM still consumes
    /// Windows virtual commit 1:1), so already-allocated dedicated VRAM,
    /// competing `dwm.exe` occupancy, and exhausted Windows virtual commit are
    /// never erased into `others == 0` or phantom `immediate_supply`.
    pub fn with_dedicated_free(mut self, dedicated: u64, dedicated_free: u64) -> Self {
        if dedicated > 0 {
            let max_add = match self.commit_headroom {
                Some(commit) => {
                    let os_imm = i128::from(self.supply.free_beyond_target)
                        + i128::from(self.supply.clean_cache);
                    let os_pos = u64::try_from(os_imm.max(0)).unwrap_or(u64::MAX);
                    commit.saturating_sub(os_pos)
                }
                None => u64::MAX,
            };
            let free = dedicated_free.min(dedicated).min(max_add);
            self.dedicated = self.dedicated.saturating_add(dedicated);
            self.dedicated_free = self.dedicated_free.saturating_add(free);
            self.total = self.total.saturating_add(dedicated);
            let add = i64::try_from(free).expect("dedicated memory fits i64");
            self.supply.free_beyond_target = self.supply.free_beyond_target.saturating_add(add);
            if matches!(self.grant, Some(HostGrant::Limit(_) | HostGrant::Budget { .. })) {
                self.cache_reserve = self
                    .cache_reserve
                    .max(unified_gpu_bank_reserve(self.reclaim_band, 0, self.total));
            }
        }
        self
    }

    pub(crate) fn dedicated(&self) -> u64 {
        self.dedicated
    }

    pub(crate) fn dedicated_free(&self) -> u64 {
        self.dedicated_free
    }

    /// Attach the largest single-heap admissible block headroom from a live
    /// multi-heap unified device grant (`Grant::max_block_left`).
    pub fn with_max_block_left(mut self, max_block_left: Option<u64>) -> Self {
        self.max_block_left = max_block_left;
        self
    }

    pub(crate) fn max_block_left(&self) -> Option<u64> {
        self.max_block_left
    }

    /// Immediate non-swapping OS-managed host RAM supply before folding in any
    /// OS-unmanaged BIOS-dedicated VRAM carve-out.
    pub(crate) fn os_immediate_supply(&self) -> i64 {
        self.os_immediate_supply
    }

    /// A device store's reading: `free` of `capacity` its grant leaves
    /// (CUDA's free, Vulkan's budget less usage), its changes showing after
    /// `lag` (the device's, held by the machine's assessment).
    ///
    /// # Panics
    /// Where the grant leaves more than the store's capacity.
    pub fn device(capacity: u64, free: u64, lag: seismic::Lag) -> Self {
        Self::device_with_limits(capacity, free, lag, seismic::StoreMemoryLimit::default())
    }

    /// A discrete device store's reading with configured `limit`
    /// (`reserve_bytes` shifts both `total` and signed `free_beyond_target`
    /// equally so `used = total - supply` stays exact; `max_bytes` sets
    /// `user_cap` without shifting `used`).
    ///
    /// # Panics
    /// Where the grant leaves more than the store's physical capacity.
    pub fn device_with_limits(
        physical_capacity: u64,
        raw_free: u64,
        lag: seismic::Lag,
        limit: seismic::StoreMemoryLimit,
    ) -> Self {
        assert!(
            raw_free <= physical_capacity,
            "invariant violated: a device's grant leaves {raw_free} of its {physical_capacity} bytes"
        );
        let reserve = limit.reserve_bytes.unwrap_or(0).min(physical_capacity);
        let total = physical_capacity.saturating_sub(reserve);
        let free_beyond_target = (i128::from(raw_free) - i128::from(reserve))
            .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
        let supply = seismic::Supply {
            free_beyond_target,
            clean_cache: 0,
            cold_reclaimable: 0,
        };
        Self {
            total,
            dedicated: 0,
            dedicated_free: 0,
            os_immediate_supply: 0,
            commit_headroom: None,
            supply,
            reclaim_band: 0,
            cache_reserve: 0,
            reserve_policy: DiscreteCacheReservePolicy::Fixed,
            unwired_uma: false,
            grant: None,
            max_block_left: None,
            paging: None,
            own_reclaimed: None,
            user_cap: limit.max_bytes,
            lag,
        }
    }

    pub(crate) fn user_cap(&self) -> Option<u64> {
        self.user_cap
    }

    /// Attach an elastic-cache-only headroom reserve to a discrete device
    /// reading (never subtracted from `budget()` or resident admission).
    pub fn with_cache_reserve(mut self, reserve: u64) -> Self {
        self.cache_reserve = reserve.min(self.total);
        self
    }

    /// Attach an elastic VRAM cache reserve policy to a discrete device reading
    /// (`DiscreteCacheReservePolicy::WddmLocal` or `TtmSpill`).
    pub fn with_reserve_policy(mut self, policy: DiscreteCacheReservePolicy) -> Self {
        self.reserve_policy = policy;
        self
    }

    /// Elastic-cache-only headroom reserved below `budget()`:
    /// - explicit device reserve attached via [`Self::with_cache_reserve`]
    ///   (e.g. discrete CUDA measured primary-context overhead), or
    /// - OS-derived UMA compaction/reclaim reserve populated by
    ///   [`Self::host_limit`] / [`Self::host_budget`] via
    ///   [`unified_gpu_bank_reserve`].
    ///
    /// Never subtracted from `budget()` or resident admission `room()`, and
    /// never excludes `cold_reclaimable`.
    pub(crate) fn cache_reserve(&self) -> u64 {
        self.cache_reserve
    }

    pub fn total(&self) -> u64 {
        self.total
    }

    /// The store's structural capacity: the most bytes it could grant the
    /// process beside nothing else, bounding a load's growth ceiling
    /// (`PlanningRoom::capacity`) independently of momentary free supply.
    /// On unified Metal (`HostGrant::Wired`), excludes
    /// [`Ceiling::execution_reserve`] so structural capacity agrees with live
    /// `Read::grant` and static assessment (`MemoryBudget::stable`).
    pub fn capacity(&self) -> u64 {
        let base = match self.grant {
            Some(HostGrant::Wired { ceiling, .. }) => {
                self.total.min(ceiling.limit).saturating_sub(ceiling.execution_reserve())
            }
            Some(HostGrant::Limit(limit)) => self.total.min(limit),
            Some(HostGrant::Budget { capacity, .. }) => self.total.min(capacity),
            None => self.total,
        };
        self.user_cap.map_or(base, |cap| base.min(cap))
    }

    pub(crate) fn supply(&self) -> seismic::Supply {
        self.supply
    }

    pub(crate) fn reclaim_band(&self) -> u64 {
        self.reclaim_band
    }

    pub(crate) fn grant(&self) -> Option<HostGrant> {
        self.grant
    }

    pub(crate) fn ceiling(&self) -> Option<Ceiling> {
        match self.grant {
            Some(HostGrant::Wired { ceiling, .. }) => Some(ceiling),
            _ => None,
        }
    }

    pub(crate) fn paging(&self) -> Option<Paging> {
        self.paging
    }

    /// The process's anonymous bytes the OS holds outside RAM, compressed
    /// or swapped, where it reports them: none for a device store.
    pub(crate) fn own_reclaimed(&self) -> Option<seismic::OwnReclaimed> {
        self.own_reclaimed
    }

    /// The clean cache that is supply: all clean, unmapped, non-dirty file
    /// cache reported by the OS (`Supply::clean_cache`). Even in a shared
    /// Linux cgroup without PSI (`harm: None, pressure: None`), clean file
    /// cache (such as freshly read GGUF model pages) is immediately
    /// reclaimable by the kernel without writing dirty pages or swapping
    /// anonymous working sets, while swap-backed `cold_reclaimable` remains
    /// excluded when `harm` is unavailable (#418).
    pub(crate) fn clean_cache_supply(&self) -> u64 {
        self.supply.clean_cache
    }

    /// Immediate non-swapping supply: free pages beyond the OS target plus
    /// monitored clean file cache, never counting swap/compressor-backed
    /// `cold_reclaimable` pages. Signed because `free_beyond_target` may be
    /// negative when the OS has dipped below its target.
    pub(crate) fn immediate_supply(&self) -> i64 {
        let clean = i64::try_from(self.clean_cache_supply()).expect("a store's bytes fit i64");
        self.supply.free_beyond_target.saturating_add(clean)
    }

    /// Structural and OS reserve policy profile of this reading, feeding the
    /// single-owner headroom calculator in [`super::headroom`].
    pub(crate) fn reserve_policy_spec(
        &self,
        max_allocation_bytes: u64,
    ) -> super::headroom::StoreReservePolicy {
        use super::headroom::{StoreReserveKind, StoreReservePolicy};
        let kind = match (self.grant, self.paging) {
            (Some(HostGrant::Wired { ceiling, .. }), _) => StoreReserveKind::WiredUnified {
                reclaim_band: self.reclaim_band,
                wired_limit: ceiling.limit,
            },
            (Some(HostGrant::Limit(_) | HostGrant::Budget { .. }), Some(_))
                if self.unwired_uma || self.cache_reserve > 0 =>
            {
                StoreReserveKind::UnwiredUnified {
                    cache_reserve: self.cache_reserve,
                    reclaim_band: self.reclaim_band,
                }
            }
            (_, Some(_)) => StoreReserveKind::Host {
                reclaim_band: self.reclaim_band,
            },
            (_, None) => StoreReserveKind::Discrete {
                policy: self.reserve_policy,
                fixed_reserve: self.cache_reserve,
            },
        };
        StoreReservePolicy {
            kind,
            max_allocation_bytes,
        }
    }

    /// OS/container reserve that unreclaimable pinned host allocations must
    /// leave untouched in immediate supply (`free_beyond_target + clean_cache`)
    /// beside `guarantee`: [`scarcity_threshold`] with `others_step = 0`
    /// (`reclaim_band + unit`) on host stores, and `0` on non-host device
    /// stores. [`Self::pinned_headroom`] and `Estimate::pinned_room` subtract
    /// `guarantee` (`others_step`) separately so total preserved immediate
    /// supply equals `scarcity_threshold(reclaim_band, unit, guarantee)`
    /// without double-counting `guarantee`.
    pub(crate) fn pinned_reserve(&self, unit: u64) -> u64 {
        self.reserve_policy_spec(u64::MAX).pinned_reserve(unit)
    }

    pub fn lag(&self) -> seismic::Lag {
        self.lag
    }
}

/// Others' cold anonymous bytes in `sample`: the machine's less the
/// process's own, where the OS gives that (Linux, a cgroup v2 of the
/// process alone). The two are read apart (the cgroup's `memory.stat`,
/// flushed lazily, and the machine's `/proc/meminfo`), and on a host where
/// the process holds nearly every inactive page its own may read past the
/// machine's by the skew: others' then count none, the least they can be.
/// That gives no cold supply, and as regrowth evidence (below) it can
/// mislead by one step at most, as any wrong evidence can.
///
/// Where the OS gives no own share (macOS, Windows, a shared cgroup) the
/// figure is the machine's and includes the process's own cold pages: any
/// of its pageable bytes (CPU buffers, host blocks, a discrete device's
/// host tier, on unified Metal what lies outside the residency set). Such
/// cold bytes are never supply (`memory::ledger`'s `cold_supply`, which
/// counts none while the process holds pageable memory there), and serve
/// only as regrowth evidence past B, which needs a rise of a whole step's
/// bytes (11-11 §4.2): a rise of the process's own aging read as others'
/// admits at most one step, whose harm sets B again, one step's faults,
/// the bound the rule already pays for wrong evidence.
fn others_cold(sample: &seismic::HostSample) -> u64 {
    match sample.cold.own {
        Some(own) => sample.cold.machine.saturating_sub(own),
        None => sample.cold.machine,
    }
}

/// A store's boundary state, fed one reading at a time ([`Self::observe`]).
#[derive(Clone, Debug, Default)]
pub(crate) struct Boundary {
    last: Option<Point>,
    /// Whether at least one non-growing stretch has spanned the counters' lag.
    judged: bool,
    quiet_since: Option<Instant>,
    step: Option<Step>,
    /// Consecutive scarce spans above `THRASH_RATE_BPS` without exogenous relief.
    thrash: Option<ThrashStreak>,
    cap: Option<Cap>,
    /// Sustained thrash excess past threshold at the latest reading, with no
    /// growth step open.
    harmed: Option<u64>,
    /// The OS's pressure level at the latest reading, where it is set.
    level: Option<seismic::PressureLevel>,
    /// Whether immediate free supply sat at or below the scarcity threshold
    /// at the latest reading.
    scarce: bool,
    /// Latest observed `evicted_anon` on the live clock (updated every reading,
    /// not only across `lag`-gated counter spans) so live compressor/swap
    /// growth triggers standing `Warn` dwell immediately inside a 1 s
    /// `host_statistics64` cache window (#383).
    last_evicted_anon: Option<u64>,
    /// When standing pressure began (or last stepped `cap` downward).
    pressure_at: Option<Instant>,
    /// The level when a pressure event or standing dwell step triggered at this reading.
    pressed: Option<seismic::PressureLevel>,
    /// The OS counts no share of the process's in the machine's harm:
    /// supply and OS pressure bound growth there.
    unjudged: bool,
    /// What the process has committed at the latest reading: B never falls
    /// below it, so a boundary sheds cache alone and never the floor the
    /// load serves with.
    committed: u64,
    /// Optional measured backing volume bandwidth (bytes/s) used to scale the
    /// paging thrash threshold proportionally to device I/O speed.
    volume_bps: Option<f64>,
}

/// What one reading gives the boundary.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Observed {
    pub(crate) paging: Paging,
    /// The live sample timestamp (distinct from `paging.counted.at`, which on
    /// macOS stays cached for up to 1 s inside `host_statistics64`).
    pub(crate) live_at: Instant,
    /// The OS's active reclaim band above the floor already subtracted from
    /// `free_beyond_target`.
    pub(crate) reclaim_band: u64,
    /// Competing-process allocation step measured by the ledger (`guarantee`).
    pub(crate) others_step: u64,
    /// What the process had physically allocated as the counters show it (at
    /// `paging.counted.at`): what physical growth steps are judged against.
    pub(crate) allocated: u64,
    /// What the process has physically allocated live at `live_at`: opens a
    /// growth step immediately even while `paging.counted.at` sits inside a
    /// stale 1 s counter cache window.
    pub(crate) live_allocated: u64,
    /// What the process holds in the ledger (`committed + cache + shed`):
    /// the unit that `cap` bounds across `import_room`, admission, and shortage.
    pub(crate) held: u64,
    /// What the process held and the supply beside it: what only others'
    /// changes move.
    pub(crate) room: u64,
    /// Immediate supply beside the process (free pages beyond target and clean
    /// file cache): bytes the OS can hand out without compressing anonymous
    /// working sets.
    pub(crate) free: u64,
    /// What one pressure event lowers B by: one block of the store's pool,
    /// the unit a shrink returns to the OS, of the cache there is.
    pub(crate) unit: u64,
    /// The pressure events the OS delivered (`seismic::PressureEvents`)
    /// that no reading of the store has taken yet
    /// (`memory::ledger::Ledger::watch_pressure`).
    pub(crate) events: u64,
    /// What the process has committed: the least B may be.
    pub(crate) committed: u64,
}

#[derive(Clone, Copy, Debug)]
struct Point {
    at: Instant,
    machine: u64,
    own: u64,
    allocated: u64,
    live_allocated: u64,
    held: u64,
    free: u64,
    room: u64,
    evicted_anon: u64,
    swap_used: u64,
}

#[derive(Clone, Copy, Debug)]
struct ThrashStreak {
    since: Instant,
    spans: u32,
    excess_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
struct Step {
    /// What the process held as the step began.
    from: u64,
    /// The reading that last saw it grow.
    grown: Instant,
    /// Whether this growth step triggered `Harm` or compression harm before closing.
    harmed: bool,
    /// OS-evicted anonymous bytes (compression/swap-out savings) when the step began.
    evicted_anon: u64,
    /// Disk swap bytes (`vm.swapusage.xsu_used` / Linux swap) when the step began.
    swap_used: u64,
}

#[derive(Clone, Copy, Debug)]
struct Cap {
    /// The most the process may hold.
    bytes: u64,
    /// The step's bytes: minimum exogenous gain before raising `bytes`.
    step: u64,
    /// Immediate free supply and `held + free` anchor captured when this cap
    /// was created (tracking the trough on others' growth, invariant under our
    /// own shrinks since `-Δheld + Δfree == 0`, and excluding `cold` so
    /// inactive page re-aging never self-lifts B).
    free: u64,
    anchor: u64,
    /// OS-evicted anonymous bytes baseline captured with `anchor` (tracking the
    /// trough as apps decompress/exit) so free pages manufactured by OS
    /// compression or swap-out (`Δfree == Δevicted_anon`) never masquerade as
    /// genuine exogenous app releases.
    evicted_anon: u64,
    /// When the current uninterrupted calm stretch under this cap began.
    calm_since: Option<Instant>,
    /// Consecutive times a probe past this wall re-triggered Harm or pressure;
    /// doubles the calm dwell before the next probe (up to
    /// `1 << CALM_PROBE_MAX_SHIFT`) and resets on a calm completed growth step
    /// or exogenous free release.
    strikes: u32,
}

impl Boundary {
    /// Fold in one reading.
    pub(crate) fn observe(&mut self, now: Observed) {
        let Observed {
            paging,
            live_at,
            reclaim_band,
            others_step,
            allocated,
            live_allocated,
            held,
            room,
            free,
            unit,
            events,
            committed,
        } = now;
        self.committed = committed;
        let seismic::Counted { at, lag } = paging.counted;
        let evicted_anon = paging.evicted_anon;
        let swap_used = paging.swap_used;
        self.harmed = None;
        let threshold = scarcity_threshold(reclaim_band, unit, others_step);
        // Track the trough of immediate `free`, `held + free`, and `evicted_anon`
        // while `cap` stands: our own shrinks preserve `held + free`
        // (`-Δheld + Δfree == 0`), OS compression/swap-out refills preserve
        // `(held + free) - evicted_anon`, and other apps' pages cycling
        // `active <-> inactive` never enter `free`, so measuring scarcity
        // against `cap.free + max(0, (held + free - cap.anchor) - (evicted_anon - cap.evicted_anon))`
        // keeps scarcity invariant under both our own shrinks and XNU/swap
        // compression refills while lifting immediately when another app
        // genuinely exits and frees RAM.
        let effective_free = match self.cap.as_mut() {
            Some(cap) => {
                cap.free = cap.free.min(free);
                cap.anchor = cap.anchor.min(held.saturating_add(free));
                cap.evicted_anon = cap.evicted_anon.min(evicted_anon);
                let evicted_delta = evicted_anon.saturating_sub(cap.evicted_anon);
                let exogenous_gain = held
                    .saturating_add(free)
                    .saturating_sub(cap.anchor)
                    .saturating_sub(evicted_delta);
                cap.free.saturating_add(exogenous_gain)
            }
            None => free,
        };
        let scarce_free = effective_free <= threshold;
        self.scarce = scarce_free;
        let prev_level = self.level;
        self.level = paging.pressure.filter(|level| *level != seismic::PressureLevel::Normal);
        let evicted_anon_grew = self
            .last_evicted_anon
            .or_else(|| self.last.map(|last| last.evicted_anon))
            .is_some_and(|prev| evicted_anon > prev);
        self.last_evicted_anon = Some(evicted_anon);
        // Immediate free + clean cache above `scarcity_threshold` means the host
        // can satisfy allocations without swapping/compressing anonymous pages
        // (e.g. Linux PSI firing on clean page-cache reclaim or compaction with
        // tens of GiB of clean cache free): never fire pressure or latch `cap`
        // while immediate supply is non-scarce.
        let mut pressure_trigger = self.level.filter(|_| events > 0 && scarce_free);
        match self.level {
            None => self.pressure_at = None,
            Some(level) => {
                let standing_dwell = match level {
                    seismic::PressureLevel::Critical if scarce_free => Some(STANDING_CRITICAL_DWELL),
                    seismic::PressureLevel::Warn if scarce_free && (paging.harm.is_none() || evicted_anon_grew) => {
                        Some(STANDING_WARN_DWELL)
                    }
                    _ => None,
                };
                match standing_dwell {
                    None => self.pressure_at = None,
                    Some(dwell) => {
                        if events > 0 || prev_level.is_none() || self.pressure_at.is_none() {
                            self.pressure_at = Some(live_at);
                        } else if unit > 0
                            && held > self.committed
                            && self.pressure_at.is_some_and(|since| live_at.saturating_duration_since(since) >= dwell)
                        {
                            pressure_trigger = Some(level);
                            self.pressure_at = Some(live_at);
                        }
                    }
                }
            }
        }
        self.pressed = pressure_trigger;
        if self.pressed.is_some() {
            // Each pressure event or standing dwell lowers B by one block
            // (or `events` blocks) even if an earlier async shrink is still
            // releasing toward the previous cap, never below committed memory.
            let step_units = events.max(1);
            let blocks = unit.saturating_mul(step_units);
            let bytes = held.saturating_sub(blocks).max(self.committed);
            let anchor = held.saturating_add(free);
            let cap = match self.cap {
                Some(cap) => {
                    let next = cap.bytes.saturating_sub(blocks).min(bytes).max(self.committed);
                    let lowered = cap.bytes.saturating_sub(next);
                    Cap {
                        bytes: next,
                        step: cap.step.saturating_add(lowered),
                        calm_since: None,
                        strikes: cap.strikes.saturating_add(1),
                        ..cap
                    }
                }
                None => Cap {
                    bytes,
                    step: blocks,
                    free,
                    anchor,
                    evicted_anon,
                    calm_since: None,
                    strikes: 0,
                },
            };
            self.cap = Some(cap);
        }
        let pressure_calm = self.level.is_none() || (self.pressed.is_none() && !scarce_free);
        let Some(harm) = paging.harm else {
            // No share of the process's is counted: nothing judges harm,
            // growth or a step; B, where pressure set it, lifts on others' release.
            self.unjudged = true;
            if pressure_calm {
                self.raise_on_exogenous_release(held, free, room, evicted_anon, unit, threshold, at);
            } else if let Some(cap) = self.cap.as_mut() {
                cap.calm_since = None;
            }
            return;
        };
        self.unjudged = false;
        let point = Point {
            at,
            machine: harm.machine,
            own: harm.own,
            allocated,
            live_allocated,
            held,
            free,
            room,
            evicted_anon,
            swap_used,
        };
        // Open a growth step immediately on live physical allocation growth even
        // while `paging.counted.at` sits inside a stale counter cache window
        // (e.g. macOS `host_statistics64` 1 s window), so a second growth can
        // never pile onto an unjudged growth before the OS counters show its
        // compression or paging effect.
        if self.judged {
            if let Some(last) = self.last {
                if live_allocated > last.live_allocated {
                    let (from, harmed, step_evicted, step_swap) = self
                        .step
                        .map_or((last.held, false, last.evicted_anon, last.swap_used), |step| {
                            (step.from, step.harmed, step.evicted_anon, step.swap_used)
                        });
                    self.step = Some(Step {
                        from,
                        grown: live_at,
                        harmed,
                        evicted_anon: step_evicted,
                        swap_used: step_swap,
                    });
                    self.quiet_since = None;
                }
            }
        }
        // Harm is judged only over spans of at least the counters' lag: a
        // share of the process's own a fold shows late is then shown.
        let Some(last) = self.last.filter(|last| last.at < at && at.duration_since(last.at) >= lag) else {
            // The growth since the judged reading, if any, opens its step at
            // the next one judged, from what was held there.
            self.last.get_or_insert(point);
            return;
        };
        self.last = Some(point);
        // λ_h: the counters' lag, over which a step's harm shows.
        let window = lag;
        let span = at.duration_since(last.at).as_secs_f64();
        let harmed = harm.machine.saturating_sub(last.machine).saturating_sub(harm.own.saturating_sub(last.own));
        let harmed_bytes = harmed.saturating_mul(paging.page_bytes);
        let rate_bps = harmed_bytes as f64 / span;
        let scarce = scarce_free;
        let relief_tol = exogenous_relief_tolerance(unit, threshold);
        let evicted_step_gain = evicted_anon.saturating_sub(last.evicted_anon);
        let no_exogenous_relief = free.saturating_sub(evicted_step_gain) <= last.free.saturating_add(relief_tol)
            && room <= last.room.saturating_add(relief_tol);
        let thrash_bps = thrash_rate_bps(self.volume_bps, paging.page_bytes);
        let excess_span = ((rate_bps - thrash_bps).max(0.0) * span).round() as u64;
        let confirmed_excess = if scarce && no_exogenous_relief && excess_span > 0 {
            let streak = self.thrash.get_or_insert(ThrashStreak {
                since: last.at,
                spans: 0,
                excess_bytes: 0,
            });
            streak.spans = streak.spans.saturating_add(1);
            streak.excess_bytes = streak.excess_bytes.saturating_add(excess_span);
            if streak.spans >= 2 && at.duration_since(streak.since) >= THRASH_CONFIRM_WINDOW {
                let confirmed = streak.excess_bytes;
                *streak = ThrashStreak { since: at, spans: 0, excess_bytes: 0 };
                Some(confirmed)
            } else {
                None
            }
        } else {
            self.thrash = None;
            None
        };
        if allocated > last.allocated {
            let (from, harmed, step_evicted, step_swap) = self
                .step
                .map_or((last.held, false, last.evicted_anon, last.swap_used), |step| {
                    (step.from, step.harmed, step.evicted_anon, step.swap_used)
                });
            self.step = Some(Step {
                from,
                grown: at.max(live_at),
                harmed,
                evicted_anon: step_evicted,
                swap_used: step_swap,
            });
            self.quiet_since = None;
        }
        let thrashing = confirmed_excess.is_some();
        let (harmful_eviction, step_compression_harm) = match self.step {
            Some(step) if unit > 0 => {
                let evicted_gain = evicted_anon.saturating_sub(step.evicted_anon);
                let swap_gain = swap_used.saturating_sub(step.swap_used);
                // Genuine eviction harm during a growth step under scarcity or OS pressure:
                // - Any disk swap growth (`swap_gain`), e.g. macOS APFS swap or Linux swap (#383).
                // - Any compression/eviction growth under non-Normal pressure (`Warn`/`Critical`)
                //   or alongside active other-app decompressions/refaults (`harmed_bytes > 0`).
                // Pure in-RAM compression of idle desktop apps on macOS (`swap_gain == 0`,
                // `pressure == Normal`, `harmed_bytes == 0`) is normal XNU VM behavior (#614).
                let harmful = if self.level.is_some() || harmed_bytes > 0 {
                    evicted_gain.max(swap_gain)
                } else {
                    swap_gain
                };
                let step_growth = held.saturating_sub(step.from);
                let harm_threshold = (step_growth / 2)
                    .max(unit / 2)
                    .min(unit.max(threshold / 2))
                    .max(1);
                let triggered = !step.harmed
                    && (scarce_free || self.level.is_some())
                    && harmful >= harm_threshold;
                (harmful, triggered)
            }
            _ => (0, false),
        };
        match self.step {
            Some(step) if thrashing || step_compression_harm => {
                // Sustained active thrashing reverts the whole step to `step.from`.
                // Growth-induced swap or pressured/active compression trims only
                // the harmful eviction overshoot (`held - harmful_eviction`, bounded
                // to `[step.from, held - unit]`), firing at most once per open step
                // (`!step.harmed`) so a multi-GB startup burst never double-subtracts
                // or throws away safe uncompressed free RAM (#383, #614).
                self.step = Some(Step { harmed: true, ..step });
                let floor_from = if thrashing {
                    step.from
                } else {
                    held.saturating_sub(harmful_eviction)
                        .min(held.saturating_sub(unit))
                        .max(step.from)
                }
                .max(self.committed);
                let delta = held.saturating_sub(floor_from).max(unit).max(paging.page_bytes);
                self.settle(Cap {
                    bytes: floor_from,
                    step: delta,
                    free,
                    anchor: held.saturating_add(free),
                    evicted_anon,
                    calm_since: None,
                    strikes: 0,
                });
            }
            Some(step) if allocated <= last.allocated && live_allocated <= last.live_allocated && last.at >= step.grown + window => {
                self.step = None;
                self.judged = true;
                if !step.harmed && harmful_eviction <= unit / 4 {
                    if let Some(cap) = self.cap.as_mut() {
                        cap.strikes = 0;
                    }
                }
            }
            Some(_) => {}
            None => {
                if let Some(excess) = confirmed_excess {
                    // Others' active working set is thrashing under scarcity:
                    // tighten B in place by the sustained excess without
                    // snapping down to lower `held`, falling below committed,
                    // or overwriting `anchor`.
                    self.harmed = Some(excess);
                    let anchor = held.saturating_add(free);
                    self.cap = Some(match self.cap {
                        Some(cap) => {
                            let next = cap.bytes.saturating_sub(excess).max(self.committed);
                            let lowered = cap.bytes.saturating_sub(next);
                            Cap {
                                bytes: next,
                                step: cap.step.saturating_add(lowered),
                                calm_since: None,
                                strikes: cap.strikes.saturating_add(1),
                                ..cap
                            }
                        }
                        None => Cap {
                            bytes: held.saturating_sub(excess).max(self.committed),
                            step: excess.max(unit).max(paging.page_bytes),
                            free,
                            anchor,
                            evicted_anon,
                            calm_since: None,
                            strikes: 0,
                        },
                    });
                }
                let since = *self.quiet_since.get_or_insert(last.at);
                if at.duration_since(since) >= window {
                    self.judged = true;
                }
            }
        }
        let calm = !thrashing && !step_compression_harm && self.thrash.is_none() && self.step.is_none() && pressure_calm;
        if calm {
            if !self.raise_on_exogenous_release(held, free, room, evicted_anon, unit, threshold, at) {
                self.probe_after_calm(held, room, unit, threshold, lag, at);
            }
        } else if let Some(cap) = self.cap.as_mut() {
            cap.calm_since = None;
        }
    }

    /// Raise (or clear) a standing cap when genuine exogenous free supply
    /// (`(held + free) - evicted_anon`, excluding `cold_reclaimable` and any
    /// free pages manufactured by OS compression/swap-out) rises above
    /// `cap.anchor - cap.evicted_anon` by at least `min_gain`. Clears `cap` to
    /// `None` only when no unverified `cold` overhang remains above the raised
    /// ceiling (`raised >= room` or `room <= held + free + unit`), so an
    /// exogenous release never triggers an unbounded leap into a known `Harm`
    /// wall. Returns whether `cap` moved.
    #[allow(clippy::too_many_arguments)]
    fn raise_on_exogenous_release(
        &mut self,
        held: u64,
        free: u64,
        room: u64,
        evicted_anon: u64,
        unit: u64,
        threshold: u64,
        at: Instant,
    ) -> bool {
        let Some(cap) = self.cap else { return false };
        let max_lift_gain = threshold.max(unit);
        let min_gain = cap.step.min(max_lift_gain).max(unit);
        let evicted_delta = evicted_anon.saturating_sub(cap.evicted_anon);
        let held_plus_free = held.saturating_add(free);
        let gain = held_plus_free.saturating_sub(cap.anchor).saturating_sub(evicted_delta);
        let free_gain = free.saturating_sub(cap.free).saturating_sub(evicted_delta);
        if gain < min_gain || free_gain < min_gain {
            return false;
        }
        let raised = cap.bytes.saturating_add(gain);
        let no_cold_overhang = room <= held_plus_free.saturating_add(unit);
        if no_cold_overhang || raised >= room {
            self.cap = None;
        } else {
            self.cap = Some(Cap {
                bytes: raised,
                free,
                anchor: held_plus_free,
                evicted_anon,
                calm_since: Some(at),
                strikes: 0,
                ..cap
            });
        }
        true
    }

    /// After sustained uninterrupted calm under a standing cap on a judged OS
    /// (never while standing OS pressure `Warn`/`Critical` is active), raise
    /// `cap.bytes` by one bounded probe increment (never clearing to `None`)
    /// with exponential backoff across consecutive wall-hit strikes.
    fn probe_after_calm(&mut self, held: u64, room: u64, unit: u64, threshold: u64, lag: Duration, at: Instant) {
        if self.level.is_some() {
            return;
        }
        let Some(cap) = self.cap.as_mut() else { return };
        if unit == 0 {
            return;
        }
        let since = *cap.calm_since.get_or_insert(at);
        let dwell = calm_probe_base(lag).saturating_mul(1u32 << cap.strikes.min(CALM_PROBE_MAX_SHIFT));
        if at.saturating_duration_since(since) < dwell {
            return;
        }
        let probe = calm_probe_bytes(unit, threshold);
        let next = cap.bytes.saturating_add(probe);
        if held.saturating_add(probe) > cap.bytes && room >= next {
            cap.bytes = next;
            cap.calm_since = Some(at);
        }
    }

    /// Hold no more than `cap` allows from now, a lower boundary standing.
    fn settle(&mut self, mut cap: Cap) {
        self.cap = Some(match self.cap {
            Some(standing) if standing.bytes <= cap.bytes => Cap {
                calm_since: None,
                strikes: standing.strikes.saturating_add(1),
                ..standing
            },
            Some(standing) => {
                cap.strikes = standing.strikes.saturating_add(1);
                cap
            }
            None => cap,
        });
    }

    /// The most the process may hold in the store, where B stands: never
    /// below what is committed at the latest reading, so B bounds the
    /// cache and the floor the load serves with is never shed to it.
    pub(crate) fn cap(&self) -> Option<u64> {
        self.cap.map(|cap| cap.bytes.max(self.committed))
    }

    /// Whether growth is admissible: no active OS pressure under scarcity, and
    /// either at least one quiet lag window has settled with no growth step's
    /// window open, or the OS counts no share of the process's (where supply
    /// and OS pressure bound growth).
    pub(crate) fn admits_growth(&self) -> bool {
        if self.level.is_some() && self.scarce {
            return false;
        }
        self.unjudged || (self.judged && self.step.is_none())
    }

    /// End any active counter span before an unmonitored idle sleep, keeping
    /// the judged state and any standing boundary B: the next reading starts a
    /// fresh span at its wake instant instead of attributing paging while asleep
    /// to one active interval.
    pub(crate) fn settle_idle(&mut self) {
        self.last = None;
        self.last_evicted_anon = None;
        self.quiet_since = None;
        self.step = None;
        self.thrash = None;
        self.harmed = None;
        self.pressed = None;
        if let Some(cap) = self.cap.as_mut() {
            cap.calm_since = None;
        }
    }

    /// Whether a growth step's window λ_h is open, so only a later reading
    /// shows whether the growth harmed others or closes.
    pub(crate) fn step_open(&self) -> bool {
        self.step.is_some()
    }

    /// Sustained thrashing excess at the latest reading with no step of the
    /// process's open, in bytes.
    pub(crate) fn harmed(&self) -> Option<u64> {
        self.harmed
    }

    /// The pressure level when an edge event or standing-pressure dwell step
    /// triggered at the latest reading.
    pub(crate) fn pressed(&self) -> Option<seismic::PressureLevel> {
        self.pressed
    }
}
