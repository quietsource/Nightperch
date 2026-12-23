//! A bank's cache on its stores' ledgers: at most ONE unified [`Cached`] entry
//! per [`BankHolding`] (`Experts`, `Host`, `Table`), holding everything the
//! holding backs above its floor.
//!
//! Slots lie in granules of the store's pool, whose entry the backend charges
//! each block once (`memory::ledger::Ledger::pool_block`): each [`Cached`]
//! entry holds logical granules and allocates none directly. A growth merges
//! its backing grant straight into the holding's single [`Cached`] entry (with
//! its installed synchronous [`CacheReclaimer`] active immediately), and
//! [`BankCache::fit`] trims it in place to the exact slots left after any
//! shrink, stop, or partial growth.

use crate::domain::BankHolding;
use crate::memory::ledger::{CacheKind, CacheReclaimer, Cached, Changes, Claim, DeviceLedgers, Ledger, Reclaim, Value};
use crate::planning::BankTier;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub(crate) struct BankCache {
    /// At most ONE unified [`Cached`] entry per [`BankHolding`].
    held: Mutex<BTreeMap<BankHolding, Cached>>,
    /// What its expert/host slots are worth per byte, as the domain last
    /// valued them ([`Self::value`]): applied to existing and future entries.
    value: Mutex<Value>,
    /// Synchronous reclaimers for each tier's bank cache entries, owned here
    /// (each holding only a weak reference to `ExpertBank`, so no cycle).
    reclaimers: Mutex<[Option<Arc<dyn CacheReclaimer>>; 2]>,
    /// Synchronous reclaimers for each held auxiliary table (`BankHolding::Table`),
    /// indexed by table index (weak refs only, so no cycle).
    table_reclaimers: Mutex<Vec<Option<Arc<dyn CacheReclaimer>>>>,
    /// Whether the host tier's open backing was registered via [`Self::open_host`].
    host_opened: AtomicBool,
    /// Per-tier ledger handles attached when the bank is served or settled,
    /// used to reconcile unreturnable residual `PoolClass::Records(rank)`
    /// `releasing` bytes after shrinks return every whole empty pool block.
    ledgers: Mutex<[Option<Ledger>; 2]>,
    /// The changes of the ledgers' scope it holds its cache in, from the
    /// bank's open: every memory change of the bank is recorded under this scope.
    changes: Arc<Changes>,
}

/// Its last holder may be a resize's or release's work on a thread of its own,
/// which outlives the bank: drop its cache entries inside a background change
/// so strict ledger scopes never observe an untracked drop.
impl Drop for BankCache {
    fn drop(&mut self) {
        let held = std::mem::take(self.held.get_mut().unwrap_or_else(std::sync::PoisonError::into_inner));
        self.changes.clone().back(|_| drop(held));
    }
}

impl BankCache {
    fn tier_of(holding: BankHolding) -> Option<BankTier> {
        match holding {
            BankHolding::Experts => Some(BankTier::Bank),
            BankHolding::Host => Some(BankTier::Host),
            BankHolding::Table { .. } => None,
        }
    }

    /// The [`CacheKind`] representing `holding` in the single ordered reclaim
    /// priority (`Spare < GraphSlots < Table < Bank < Prefix < Drafter < Vision`).
    pub(crate) fn cache_kind(holding: BankHolding) -> CacheKind {
        match holding {
            BankHolding::Experts | BankHolding::Host => CacheKind::Bank,
            BankHolding::Table { .. } => CacheKind::Table,
        }
    }

    /// A bank's cache on the ledgers of `changes`' scope, holding nothing.
    pub(crate) fn new(changes: Arc<Changes>) -> Self {
        Self {
            held: Mutex::default(),
            value: Mutex::new(Value::NONE),
            reclaimers: Mutex::new([None, None]),
            table_reclaimers: Mutex::default(),
            host_opened: AtomicBool::new(false),
            ledgers: Mutex::new([None, None]),
            changes,
        }
    }

    /// Attach `ledgers` for reconciling unreturnable residual
    /// `PoolClass::Records(rank)` `releasing` bytes after shrink returns.
    pub(crate) fn attach_ledgers(&self, ledgers: &DeviceLedgers) {
        let mut guard = self.ledgers.lock().expect("bank ledgers");
        guard[BankTier::Bank.index()] = Some(ledgers.of(BankTier::Bank).clone());
        guard[BankTier::Host.index()] = Some(ledgers.of(BankTier::Host).clone());
    }

    /// Reconcile any unreturnable residual `releasing` bytes on `tier`'s
    /// `PoolClass::Records(rank)` entry back into `allocated` (`own_spare`)
    /// once all whole empty blocks have returned and no async release is in
    /// flight, so `self.releasing` / `shed` / `active_shrink` never leak.
    pub(crate) fn reconcile_records_releasing(&self, tier: BankTier) {
        let ledger = self.ledgers.lock().expect("bank ledgers")[tier.index()].clone();
        if let Some(ledger) = ledger {
            ledger.reconcile_pool_releasing(ledger.records_class());
        }
    }

    /// Install `reclaimer` for `tier` before any cache entry of `tier` is
    /// created, so every `Bank` cache entry carries its [`Reclaim::Backed`]
    /// reclaimer from creation.
    pub(crate) fn set_reclaimer(&self, tier: BankTier, reclaimer: Arc<dyn CacheReclaimer>) {
        self.reclaimers.lock().expect("bank reclaimers")[tier.index()] = Some(reclaimer);
    }

    /// Install `reclaimer` for stored table `table` (`BankHolding::Table`) so
    /// synchronous admission reclaim can shrink lower-priority `CacheKind::Table`
    /// entries before evicting resident routed experts (`CacheKind::Bank`).
    pub(crate) fn set_table_reclaimer(&self, table: usize, reclaimer: Arc<dyn CacheReclaimer>) {
        let mut reclaimers = self.table_reclaimers.lock().expect("table reclaimers");
        if reclaimers.len() <= table {
            reclaimers.resize_with(table + 1, || None);
        }
        reclaimers[table] = Some(reclaimer);
    }

    /// The [`Reclaim`] policy for a cache entry of `holding`: `Reclaim::Backed`
    /// with the tier's installed reclaimer for `Experts`/`Host`, and the
    /// table's installed reclaimer for `Table` (falling back to `Unbacked` in
    /// unit tests without tables).
    pub(crate) fn reclaim_for(&self, holding: BankHolding) -> Reclaim {
        match holding {
            BankHolding::Experts | BankHolding::Host => {
                let tier = Self::tier_of(holding).expect("Experts/Host have a BankTier");
                let guard = self.reclaimers.lock().expect("bank reclaimers");
                let reclaimer = guard[tier.index()]
                    .as_ref()
                    .unwrap_or_else(|| panic!("invariant violated: {tier:?} bank cache created before its reclaimer was installed"));
                Reclaim::Backed(Arc::downgrade(reclaimer))
            }
            BankHolding::Table { table } => {
                let guard = self.table_reclaimers.lock().expect("table reclaimers");
                match guard.get(table).and_then(Option::as_ref) {
                    Some(reclaimer) => Reclaim::Backed(Arc::downgrade(reclaimer)),
                    None => Reclaim::Unbacked,
                }
            }
        }
    }

    /// Turn a host tier's open backing claim (`host`) into [`CacheKind::Bank`]
    /// with its installed host reclaimer immediately so host admissions can
    /// reclaim it even while `back_host` is still running.
    ///
    /// # Panics
    /// Where a host tier has no backing's claim, a claim has no host tier, or
    /// the host tier's backing is opened more than once.
    pub(crate) fn open_host(&self, host_slots: u64, host: Option<Claim>) {
        match (host_slots > 0, host) {
            (true, Some(claim)) => {
                assert!(
                    !self.host_opened.swap(true, Ordering::AcqRel),
                    "invariant violated: a host tier's backing opened twice"
                );
                let reclaim = self.reclaim_for(BankHolding::Host);
                let cached = self.changes.back(|_| claim.into_backed_cache(CacheKind::Bank, reclaim));
                self.hold(BankHolding::Host, cached);
            }
            (false, None) => {}
            (true, None) => panic!("invariant violated: a host tier opened without its backing's claim"),
            (false, Some(_)) => panic!("invariant violated: a host tier's backing claimed for a bank without one"),
        }
    }

    /// Whether the host tier's open backing has been registered via [`Self::open_host`].
    pub(crate) fn host_opened(&self) -> bool {
        self.host_opened.load(Ordering::Acquire)
    }

    /// The cache as a served bank takes it on `ledgers`: of the scope it
    /// opened on, with its host tier's open backing registered if and only if
    /// `host_slots > 0`.
    ///
    /// # Panics
    /// Where either does not hold.
    pub(crate) fn served_on(&self, ledgers: &DeviceLedgers, host_slots: u64) {
        assert!(
            Arc::ptr_eq(&self.changes, ledgers.changes()),
            "invariant violated: a bank served on ledgers of another scope than it opened on"
        );
        let host_opened = self.host_opened.load(Ordering::Acquire);
        if host_slots > 0 {
            assert!(host_opened, "invariant violated: a host tier served without its backing opened");
        } else {
            assert!(!host_opened, "invariant violated: a bank without host slots served with a host backing opened");
        }
        self.attach_ledgers(ledgers);
    }

    /// The changes of the scope it holds its cache in.
    pub(crate) fn changes(&self) -> &Arc<Changes> {
        &self.changes
    }

    /// Fold `cache` into `holding`'s single [`Cached`] entry on the ledger (or
    /// drop it immediately if 0 bytes), preserving `self.value` for expert and
    /// host tiers.
    pub(crate) fn hold(&self, holding: BankHolding, cache: Cached) {
        if cache.bytes() == 0 {
            self.changes.back(|_| drop(cache));
            return;
        }
        let value = *self.value.lock().expect("bank cache value");
        let mut held = self.held.lock().expect("bank cache");
        if let Some(existing) = held.get_mut(&holding) {
            if existing.bytes() == 0 {
                if Self::tier_of(holding).is_some() {
                    cache.value(value);
                }
                let old = std::mem::replace(existing, cache);
                drop(held);
                self.changes.back(|_| drop(old));
                return;
            }
            // Merge under `changes.back` so dropping the emptied source entry
            // is recorded inside a change.
            self.changes.back(|_| existing.merge_from(cache));
            if Self::tier_of(holding).is_some() {
                existing.value(value);
            }
        } else {
            if Self::tier_of(holding).is_some() {
                cache.value(value);
            }
            held.insert(holding, cache);
        }
    }

    /// Value its expert/host slots at `value` per byte (`memory::ledger::Cached::value`).
    /// Auxiliary tables (`CacheKind::Table`) stay at `Value::NONE` so they
    /// always reclaim before resident routed experts.
    pub(crate) fn value(&self, value: Value) {
        *self.value.lock().expect("bank cache value") = value;
        let held = self.held.lock().expect("bank cache");
        for (holding, cached) in held.iter() {
            if Self::tier_of(*holding).is_some() && cached.bytes() > 0 {
                cached.value(value);
            }
        }
    }

    /// Turn a growth backing `claim` (`Ledger::backing` / `backing_pinned`)
    /// into [`CacheKind::Bank`] / [`CacheKind::Table`] with its installed
    /// [`Reclaim::Backed`] reclaimer and merge it straight into `holding`'s
    /// single [`Cached`] entry so synchronous admission reclaim can reclaim
    /// running growths immediately without waiting for `advance()`.
    pub(crate) fn grow(&self, holding: BankHolding, claim: Claim) {
        let reclaim = self.reclaim_for(holding);
        let kind = Self::cache_kind(holding);
        let cached = self.changes.back(|_| claim.into_backed_cache(kind, reclaim));
        self.hold(holding, cached);
    }

    /// Trim `holding`'s single [`Cached`] entry in place to hold at most
    /// `above` bytes (the exact charge of slots currently backed above floor),
    /// removing and dropping the entry once it reaches 0 bytes.
    pub(crate) fn fit(&self, holding: BankHolding, above: u64) {
        let dropped = {
            let mut held = self.held.lock().expect("bank cache");
            if above == 0 {
                held.remove(&holding)
            } else if let Some(cached) = held.get_mut(&holding) {
                if cached.bytes() == 0 {
                    held.remove(&holding)
                } else {
                    cached.shrink_to(above);
                    None
                }
            } else {
                None
            }
        };
        if let Some(dropped) = dropped {
            self.changes.back(|_| drop(dropped));
        }
    }

    /// Live cache bytes currently held on the ledger for `holding`.
    pub(crate) fn bytes(&self, holding: BankHolding) -> u64 {
        self.held
            .lock()
            .expect("bank cache")
            .get(&holding)
            .map_or(0, Cached::bytes)
    }

    /// Bytes by which `holding`'s backed slots above floor (`above`) exceed its
    /// live ledger cache entry (e.g. after an `InFlight` shortage relief or
    /// unconditional driver overshoot logically yielded bytes from the entry).
    /// Derived directly from the single ledger entry — zero shadow
    /// `owed`/`shortage_shed` bookkeeping.
    pub(crate) fn deficit(&self, holding: BankHolding, above: u64) -> u64 {
        above.saturating_sub(self.bytes(holding))
    }

}
