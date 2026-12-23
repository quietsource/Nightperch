//! Unified `P >= 1` multi-device state backing under one logical owner.
//!
//! [`MeshStateStore`] owns the slab-binding rights ([`StoreBindings`]) of one
//! or more per-rank [`StateStore`]s. Every rank holds a [`StateStore`] built
//! from its sharded `HistoryDomainPlan` (e.g. `kv_heads_p`, `value_heads_p`),
//! sharing identical `context_capacity`, logical domain layout (`kind`,
//! `page_rows`, reserved `capacity`), and recurrent presence across all ranks.
//!
//! At construction, [`MeshStateStore`] seals one immutable [`MeshPlacement`]
//! binding exact rank order and per-rank KV geometry (`row_bytes`, `slab_rows`,
//! `has_recurrent`). Every [`MeshSequenceState`], [`MeshCheckpoint`], and
//! tentative advance carries an `Rc<MeshPlacement>` from reservation through
//! commit so ranks cannot drift, swap, or reorder across a submission boundary.
//!
//! When `P == 1`, every type stores its single rank inline (`PerRank::Single`)
//! and delegates directly to [`StateStore`] with zero extra heap allocations
//! and zero synchronization overhead. When `P > 1`, every fallible mutation
//! (`provision`, `prepare_advance`, `commit`, `relocate`, etc.) either succeeds
//! across all `P` ranks or unwinds every already-mutated rank `0..p` back to
//! its exact pre-call state so no rank can ever drift out of lockstep.

#![allow(clippy::result_large_err)]

use std::cell::Cell;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_MESH_REQUEST_ID: AtomicU64 = AtomicU64::new(1);

fn next_mesh_request_id() -> u64 {
    NEXT_MESH_REQUEST_ID.fetch_add(1, Ordering::Relaxed)
}

struct RequestLifecycleHooks {
    on_close: Box<dyn Fn(u64)>,
    on_merge: Box<dyn Fn(u64, u64)>,
}

/// Single-owner RAII lease for one logical request ID on a [`MeshStateStore`].
///
/// Allocated only when request-lifecycle hooks are installed. Dropping the last
/// live sequence / advance handle owning this lease invokes `hooks.on_close(id)`
/// exactly once, unless disarmed by [`MeshTransaction::commit`] right after
/// `hooks.on_merge(from, into)` merges an ephemeral transactional working fork
/// into its bound caller.
struct RequestLease {
    id: u64,
    disarmed: Cell<bool>,
    hooks: Rc<RequestLifecycleHooks>,
}

impl RequestLease {
    fn new_if_needed(hooks: Option<&Rc<RequestLifecycleHooks>>) -> Option<Rc<Self>> {
        hooks.map(|hooks| {
            Rc::new(Self {
                id: next_mesh_request_id(),
                disarmed: Cell::new(false),
                hooks: Rc::clone(hooks),
            })
        })
    }

    fn disarm(&self) {
        self.disarmed.set(true);
    }
}

impl Drop for RequestLease {
    fn drop(&mut self) {
        if !self.disarmed.get() {
            (self.hooks.on_close)(self.id);
        }
    }
}

use super::{
    BankHandle, Error, GrowthChoice, HistoryDomainId, HistoryDomainKind, OwnedAdvanceBindings,
    OwnedAdvanceResolution, OwnedChainAdvance, OwnedChainedAdvance, OwnedStateAdvance,
    OwnedTailRelocation, RowDemand, SequenceState, StateCheckpoint, StateStore, StoreBindings,
    StoreCopy,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DomainGeometry {
    kind: HistoryDomainKind,
    page_rows: usize,
    capacity: usize,
}

/// Per-rank physical KV geometry bound into a [`MeshPlacement`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankPlacement {
    pub rank: usize,
    pub domain_row_bytes: Vec<u64>,
    pub domain_slab_rows: Vec<usize>,
    pub has_recurrent: bool,
}

/// Immutable ranked placement binding rank order and per-rank KV geometry from
/// store construction and reservation through commit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshPlacement {
    context_capacity: usize,
    domains: Vec<DomainGeometry>,
    ranks: Vec<RankPlacement>,
}

impl MeshPlacement {
    fn from_ranks(ranks: &[StoreBindings]) -> Self {
        let r0 = &ranks[0];
        let domains = r0
            .domains
            .iter()
            .map(|domain| DomainGeometry {
                kind: domain.kind,
                page_rows: domain.page_rows,
                capacity: domain.capacity,
            })
            .collect();
        let rank_placements = ranks
            .iter()
            .enumerate()
            .map(|(rank, bindings)| RankPlacement {
                rank,
                domain_row_bytes: bindings.domains.iter().map(|d| d.row_bytes).collect(),
                domain_slab_rows: bindings.domains.iter().map(|d| d.slab_rows).collect(),
                has_recurrent: bindings.has_recurrent_components(),
            })
            .collect();
        Self {
            context_capacity: r0.context_capacity,
            domains,
            ranks: rank_placements,
        }
    }

    fn rank_count(&self) -> usize {
        self.ranks.len()
    }

    pub fn rank(&self, rank: usize) -> Option<&RankPlacement> {
        self.ranks.get(rank)
    }

    fn verify_store_order(&self, stores: &[&Rc<StateStore>]) -> bool {
        stores.len() == self.ranks.len()
            && stores
                .iter()
                .zip(&self.ranks)
                .all(|(store, expected)| {
                    store.context_capacity == self.context_capacity
                        && store.has_recurrent_components() == expected.has_recurrent
                        && store.domains.len() == self.domains.len()
                        && store
                            .domains
                            .iter()
                            .enumerate()
                            .all(|(d, domain)| {
                                domain.kind == self.domains[d].kind
                                    && domain.page_rows == self.domains[d].page_rows
                                    && domain.capacity == self.domains[d].capacity
                                    && domain.row_bytes == expected.domain_row_bytes[d]
                                    && domain.slab_rows == expected.domain_slab_rows[d]
                            })
                })
    }
}

/// Non-empty per-rank storage that avoids heap allocation for the `P == 1`
/// single-device degenerate case.
enum PerRank<T> {
    Single(T),
    Multi(Vec<T>),
}

impl<T> PerRank<T> {
    fn from_vec(mut items: Vec<T>) -> Result<Self, Error> {
        match items.len() {
            0 => Err(Error::Request(
                "mesh state store requires at least one rank".into(),
            )),
            1 => Ok(Self::Single(items.pop().expect("len == 1"))),
            _ => Ok(Self::Multi(items)),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Single(_) => 1,
            Self::Multi(items) => items.len(),
        }
    }

    fn first(&self) -> &T {
        match self {
            Self::Single(item) => item,
            Self::Multi(items) => &items[0],
        }
    }

    fn as_slice(&self) -> &[T] {
        match self {
            Self::Single(item) => std::slice::from_ref(item),
            Self::Multi(items) => items.as_slice(),
        }
    }

    fn get(&self, rank: usize) -> Option<&T> {
        self.as_slice().get(rank)
    }

    fn map<U>(self, mut f: impl FnMut(T) -> U) -> PerRank<U> {
        match self {
            Self::Single(item) => PerRank::Single(f(item)),
            Self::Multi(items) => PerRank::Multi(items.into_iter().map(f).collect()),
        }
    }

    fn map_ref<U>(&self, mut f: impl FnMut(&T) -> U) -> PerRank<U> {
        match self {
            Self::Single(item) => PerRank::Single(f(item)),
            Self::Multi(items) => PerRank::Multi(items.iter().map(f).collect()),
        }
    }

    fn try_map_ref<U, E>(&self, mut f: impl FnMut(&T) -> Result<U, E>) -> Result<PerRank<U>, E> {
        match self {
            Self::Single(item) => Ok(PerRank::Single(f(item)?)),
            Self::Multi(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(f(item)?);
                }
                Ok(PerRank::Multi(out))
            }
        }
    }
}

/// One logical state store backed by `P >= 1` per-rank [`StateStore`]s.
///
/// Owns every rank's [`StoreBindings`] so no rank's slabs can be grown or
/// shrunk independently. At construction, verifies that all ranks agree on
/// `context_capacity`, logical stored domain count, each domain's
/// [`HistoryDomainKind`], `page_rows`, reserved `capacity`, and whether
/// recurrent components are present, and binds an immutable [`MeshPlacement`]
/// that travels from reservation through commit.
pub struct MeshStateStore {
    ranks: PerRank<StoreBindings>,
    placement: Rc<MeshPlacement>,
    request_hooks: Option<Rc<RequestLifecycleHooks>>,
}

impl MeshStateStore {
    /// Wrap `P >= 1` per-rank [`StoreBindings`] under one logical owner.
    ///
    /// Returns [`Error::Request`] if `ranks` is empty, if any rank holds a
    /// non-pristine allocation (live claims, reserved/grown slabs), or if any
    /// rank disagrees with rank 0 on `context_capacity`, `bank_capacity`,
    /// logical stored domain count, domain kind, `page_rows`, reserved row
    /// `capacity`, or recurrent presence.
    pub fn new(ranks: Vec<StoreBindings>) -> Result<Self, Error> {
        let ranks = PerRank::from_vec(ranks)?;
        for (rank_index, rank) in ranks.as_slice().iter().enumerate() {
            if !rank.store.is_pristine() {
                return Err(Error::Request(format!(
                    "mesh rank {rank_index} store allocation is not pristine and empty"
                )));
            }
        }
        if let PerRank::Multi(items) = &ranks {
            let r0 = &items[0];
            for (rank_index, rank) in items.iter().enumerate().skip(1) {
                if rank.context_capacity != r0.context_capacity {
                    return Err(Error::Request(format!(
                        "mesh rank {rank_index} context_capacity {} disagrees with rank 0 ({})",
                        rank.context_capacity, r0.context_capacity
                    )));
                }
                if rank.bank_capacity != r0.bank_capacity {
                    return Err(Error::Request(format!(
                        "mesh rank {rank_index} bank_capacity {:?} disagrees with rank 0 ({:?})",
                        rank.bank_capacity, r0.bank_capacity
                    )));
                }
                if rank.domains.len() != r0.domains.len() {
                    return Err(Error::Request(format!(
                        "mesh rank {rank_index} has {} history domains where rank 0 has {}",
                        rank.domains.len(),
                        r0.domains.len()
                    )));
                }
                if rank.has_recurrent_components() != r0.has_recurrent_components() {
                    return Err(Error::Request(format!(
                        "mesh rank {rank_index} recurrent component presence disagrees with rank 0"
                    )));
                }
                for (domain_index, (d0, dp)) in
                    r0.domains.iter().zip(&rank.domains).enumerate()
                {
                    if dp.kind != d0.kind {
                        return Err(Error::Request(format!(
                            "mesh rank {rank_index} domain {domain_index} kind {:?} disagrees with rank 0 ({:?})",
                            dp.kind, d0.kind
                        )));
                    }
                    if dp.page_rows != d0.page_rows {
                        return Err(Error::Request(format!(
                            "mesh rank {rank_index} domain {domain_index} page_rows {} disagrees with rank 0 ({})",
                            dp.page_rows, d0.page_rows
                        )));
                    }
                    if dp.capacity != d0.capacity {
                        return Err(Error::Request(format!(
                            "mesh rank {rank_index} domain {domain_index} logical capacity {} disagrees with rank 0 ({})",
                            dp.capacity, d0.capacity
                        )));
                    }
                }
            }
        }
        let placement = Rc::new(MeshPlacement::from_ranks(ranks.as_slice()));
        Ok(Self {
            ranks,
            placement,
            request_hooks: None,
        })
    }

    /// Install paired request-lifecycle hooks (`on_close(id)` and
    /// `on_merge(from, into)`) owned jointly by [`RequestLease`] and
    /// [`MeshTransaction`].
    pub fn set_request_lifecycle_hooks(
        &mut self,
        on_close: impl Fn(u64) + 'static,
        on_merge: impl Fn(u64, u64) + 'static,
    ) {
        self.request_hooks = Some(Rc::new(RequestLifecycleHooks {
            on_close: Box::new(on_close),
            on_merge: Box::new(on_merge),
        }));
    }

    /// The immutable ranked placement bound by this store.
    pub fn placement(&self) -> &MeshPlacement {
        &self.placement
    }

    pub fn rank_store(&self, rank: usize) -> &Rc<StateStore> {
        &self.ranks.get(rank).expect("rank in bounds").store
    }

    pub fn history_domain_kind(&self, domain: HistoryDomainId) -> HistoryDomainKind {
        self.ranks.first().history_domain_kind(domain)
    }

    pub fn history_page_rows(&self, domain: HistoryDomainId) -> usize {
        self.ranks.first().history_page_rows(domain)
    }

    pub fn has_recurrent_components(&self) -> bool {
        self.ranks.first().has_recurrent_components()
    }

    pub fn referenced_bytes(&self) -> u64 {
        match &self.ranks {
            PerRank::Single(rank) => rank.referenced_bytes(),
            PerRank::Multi(ranks) => ranks.iter().map(|rank| rank.referenced_bytes()).sum(),
        }
    }

    pub fn occupied_bytes(&self) -> u64 {
        match &self.ranks {
            PerRank::Single(rank) => rank.occupied_bytes(),
            PerRank::Multi(ranks) => ranks.iter().map(|rank| rank.occupied_bytes()).sum(),
        }
    }

    /// Release every unreferenced history and recurrent slab across all ranks
    /// (`StoreBindings::shrink_by_pool`) and synchronously return emptied pool
    /// blocks to the device driver (`Pool::return_freed_sync`). Returns total
    /// bytes returned across all ranks.
    pub fn shrink_and_return_freed(&mut self) -> Result<u64, Error> {
        fn shrink_rank(rank: &mut StoreBindings) -> Result<u64, Error> {
            let next = crate::NextSteps::default();
            let freed = rank.shrink_by_pool(&next)?;
            let mut returned = rank
                .pool()
                .return_freed_sync(freed.history)
                .map_err(Error::Tensor)?;
            if let Some(rpool) = rank.recurrent_pool() {
                returned += rpool
                    .return_freed_sync(freed.recurrent)
                    .map_err(Error::Tensor)?;
            }
            Ok(returned)
        }
        match &mut self.ranks {
            PerRank::Single(rank) => shrink_rank(rank),
            PerRank::Multi(ranks) => {
                let mut total = 0u64;
                for rank in ranks.iter_mut() {
                    total += shrink_rank(rank)?;
                }
                Ok(total)
            }
        }
    }

    /// Provision backing slabs across all ranks for one step's `demands` and
    /// `banks` free recurrent banks.
    ///
    /// For `P == 1`, delegates directly to `ranks[0]` with zero extra
    /// allocations. For `P > 1`, if rank `p` fails (e.g. [`Error::Capacity`],
    /// [`Error::BanksExhausted`], or [`Error::Tensor`]), every newly backed or
    /// admitted slab on ranks `0..=p` is unwound and returned to its pool
    /// before returning `Err`.
    pub fn provision(&mut self, demands: &[RowDemand], banks: usize) -> Result<(), Error> {
        match &mut self.ranks {
            PerRank::Single(rank) => {
                rank.provision_with_growth(demands, &[], banks, GrowthChoice::Preferred)
            }
            PerRank::Multi(ranks) => {
                let mut snapshots = Vec::with_capacity(ranks.len());
                for index in 0..ranks.len() {
                    let snapshot = ranks[index].store.provision_snapshot();
                    if let Err(error) = ranks[index].provision_with_growth(
                        demands,
                        &[],
                        banks,
                        GrowthChoice::Preferred,
                    ) {
                        // Unwind rank `index` (in case it partially mutated) and all
                        // earlier ranks `0..index` in reverse order.
                        ranks[index].store.rollback_provision(snapshot)?;
                        for (prev, prev_snapshot) in ranks[..index].iter().zip(snapshots).rev() {
                            prev.store.rollback_provision(prev_snapshot)?;
                        }
                        return Err(error);
                    }
                    snapshots.push(snapshot);
                }
                Ok(())
            }
        }
    }

    /// Create a fresh logical sequence across all `P` ranks, bound to this
    /// store's [`MeshPlacement`].
    pub fn create(&self) -> Result<MeshSequenceState, Error> {
        Ok(MeshSequenceState {
            ranks: self.ranks.try_map_ref(|rank| rank.create())?,
            placement: self.placement.clone(),
            committed_tokens: Vec::new(),
            request_id: RequestLease::new_if_needed(self.request_hooks.as_ref()),
        })
    }

    /// Prepare an advance of `count` committed rows across all `P` ranks.
    /// If any rank fails, all earlier ranks abort atomically and the unchanged
    /// [`MeshSequenceState`] is returned alongside the error.
    pub fn prepare_advance(
        &self,
        state: MeshSequenceState,
        count: usize,
    ) -> Result<MeshOwnedAdvance, (MeshSequenceState, Error)> {
        self.prepare_advance_rows(state, count, 0, 0)
    }

    /// Prepare an advance of `(committed, acceptable, front)` rows across all
    /// `P` ranks. Atomic across ranks: failure on rank `p` aborts ranks `0..p`
    /// before returning `Err`.
    pub fn prepare_advance_rows(
        &self,
        state: MeshSequenceState,
        committed: usize,
        acceptable: usize,
        front: usize,
    ) -> Result<MeshOwnedAdvance, (MeshSequenceState, Error)> {
        if !state.belongs_to(self) {
            return Err((
                state,
                Error::Request("sequence state does not belong to this mesh state store".into()),
            ));
        }
        MeshOwnedAdvance::begin_rows(state, committed, acceptable, front)
    }

    /// Commit `accepted` rows of `advance` across all `P` ranks atomically.
    pub fn commit(
        &self,
        advance: MeshOwnedAdvance,
        accepted: usize,
    ) -> Result<MeshAdvanceResolution, (MeshSequenceState, Error)> {
        if !advance.belongs_to(self) {
            return Err((
                advance.abort(),
                Error::Request("advance does not belong to this mesh state store".into()),
            ));
        }
        advance.commit(accepted)
    }

    /// Commit every row of `advance` across all `P` ranks atomically.
    pub fn commit_all(
        &self,
        advance: MeshOwnedAdvance,
    ) -> Result<MeshAdvanceResolution, (MeshSequenceState, Error)> {
        if !advance.belongs_to(self) {
            return Err((
                advance.abort(),
                Error::Request("advance does not belong to this mesh state store".into()),
            ));
        }
        advance.commit_all()
    }

    /// Prepare a multi-chunk prompt-group chain across all `P` ranks atomically,
    /// delegating directly to each rank's [`OwnedStateAdvance::chained`] and
    /// [`OwnedChainedAdvance::chained`] (alternating two recurrent banks across
    /// arbitrarily many chunks). Failure on any rank or chunk unwinds every
    /// already-prepared rank and returns the unchanged [`MeshSequenceState`].
    pub fn prepare_chain(
        &self,
        state: MeshSequenceState,
        chunk_lens: &[usize],
    ) -> Result<MeshChainAdvance, (MeshSequenceState, Error)> {
        if !state.belongs_to(self) {
            return Err((
                state,
                Error::Request("sequence state does not belong to this mesh state store".into()),
            ));
        }
        MeshChainAdvance::begin(state, chunk_lens)
    }

    /// Commit every chunk of `chain` across all `P` ranks atomically.
    pub fn commit_chain(
        &self,
        chain: MeshChainAdvance,
    ) -> Result<MeshSequenceState, (MeshSequenceState, Error)> {
        if !chain.belongs_to(self) {
            return Err((
                chain.abort(),
                Error::Request("chain advance does not belong to this mesh state store".into()),
            ));
        }
        Ok(chain.commit_all())
    }

    /// Abort `chain` across all `P` ranks, releasing every tentative chunk's
    /// KV claims and alternating recurrent banks and recovering the unchanged
    /// source [`MeshSequenceState`].
    pub fn abort_chain(&self, chain: MeshChainAdvance) -> MeshSequenceState {
        chain.abort()
    }

    /// Abort `advance` across all `P` ranks, releasing every tentative claim
    /// and recovering the unchanged source [`MeshSequenceState`].
    pub fn abort(&self, advance: MeshOwnedAdvance) -> MeshSequenceState {
        advance.abort()
    }

    /// Close a sequence, releasing its claims across all `P` ranks.
    pub fn close(&self, state: MeshSequenceState) {
        state.close();
    }

    /// Acquire one free recurrent bank across all `P` ranks (distinct from the
    /// zero seed bank and from every live sequence's `previous_bank` and
    /// `following_bank`). Atomic: if any rank fails, all previously acquired
    /// banks are released on drop.
    pub fn acquire_scratch_bank(&self) -> Result<MeshScratchBank, Error> {
        Ok(MeshScratchBank {
            ranks: self.ranks.try_map_ref(|rank| rank.store.successor_bank())?,
        })
    }
}

/// RAII lease of one free recurrent bank across all `P` ranks.
///
/// Dropping this handle returns the leased banks to each rank's free list.
/// Callers that cannot prove GPU quiescence must `std::mem::forget` it so
/// unquiesced GPU work can never touch a recycled bank.
pub struct MeshScratchBank {
    ranks: PerRank<BankHandle>,
}

impl MeshScratchBank {
    /// Physical recurrent bank index leased on `rank`.
    pub fn bank_index(&self, rank: usize) -> Option<usize> {
        self.ranks.get(rank).map(BankHandle::index)
    }
}

/// One logical sequence state spanning all `P >= 1` ranks of a
/// [`MeshStateStore`], carrying its bound [`MeshPlacement`].
pub struct MeshSequenceState {
    ranks: PerRank<SequenceState>,
    placement: Rc<MeshPlacement>,
    /// Full committed token history for exact `Operator::NGramInput`
    /// (`NGramHash::rows`) recovery across continuations and interior forks.
    /// Owned per-sequence and updated strictly on commit (never before commit
    /// or shared across sequences).
    committed_tokens: Vec<u64>,
    /// Optional logical request identity lease for per-request expert-watcher
    /// isolation (`None` when lifecycle hooks are uninstalled).
    request_id: Option<Rc<RequestLease>>,
}

/// Sentinel stored in [`MeshSequenceState::committed_tokens`] for a media
/// position blocked under `NGramMedia::Blocking` (never a valid token ID).
pub const BLOCKED_NGRAM_TOKEN: u64 = u64::MAX;

impl MeshSequenceState {
    /// Stable logical request ID owned by this sequence (`0` when request
    /// lifecycle hooks are uninstalled).
    pub fn request_id(&self) -> u64 {
        self.request_id.as_ref().map_or(0, |lease| lease.id)
    }

    /// Begin a transactional multi-step update bound to `self`: forks a
    /// working sequence from `self`'s checkpoint and retains `self` inside the
    /// returned [`MeshTransaction`].
    ///
    /// - Calling [`MeshTransaction::commit`] with `working_fork` (after all
    ///   chunks succeed) atomically runs the store's `on_merge(work_id, caller_id)`
    ///   hook, disarms `working_fork`'s ephemeral lease, transfers `self`'s
    ///   live lease onto `working_fork`, and drops `self`'s superseded state.
    /// - Calling [`MeshTransaction::abort`] (or dropping `working_fork` + `tx`)
    ///   fires `on_close(work_id)` and returns `self` untouched.
    pub fn begin_transaction(self) -> (MeshTransaction, MeshSequenceState) {
        let work = self.checkpoint().fork();
        (MeshTransaction { caller: self }, work)
    }

    /// Full committed token history owned by this sequence.
    pub fn committed_tokens(&self) -> &[u64] {
        &self.committed_tokens
    }

    /// Record committed tokens into this sequence's history (call strictly
    /// after `commit_all` / `commit` succeeds).
    pub fn record_committed_tokens(&mut self, tokens: &[i32]) {
        self.record_committed_tokens_with_media(tokens, |_| false);
    }

    /// Record committed tokens into this sequence's history, marking positions
    /// where `is_blocked_media(index)` is true with [`BLOCKED_NGRAM_TOKEN`].
    pub fn record_committed_tokens_with_media(
        &mut self,
        tokens: &[i32],
        is_blocked_media: impl Fn(usize) -> bool,
    ) {
        self.committed_tokens
            .extend(tokens.iter().enumerate().map(|(i, &t)| {
                if is_blocked_media(i) {
                    BLOCKED_NGRAM_TOKEN
                } else {
                    t as u64
                }
            }));
    }

    pub fn rank_count(&self) -> usize {
        self.ranks.len()
    }

    pub fn rank(&self, rank: usize) -> Option<&SequenceState> {
        self.ranks.get(rank)
    }

    fn belongs_to(&self, store: &MeshStateStore) -> bool {
        if !Rc::ptr_eq(&self.placement, &store.placement) {
            return false;
        }
        let states = self.ranks.as_slice();
        let stores = store.ranks.as_slice();
        states.len() == stores.len()
            && states
                .iter()
                .zip(stores)
                .all(|(state, bindings)| state.belongs_to(&bindings.store))
    }

    pub fn position(&self) -> usize {
        self.ranks.first().position()
    }

    pub fn supports_unbounded_interior_fork(&self) -> bool {
        self.ranks
            .as_slice()
            .iter()
            .all(SequenceState::supports_unbounded_interior_fork)
    }

    /// Page-rounded row demands for appending `rows` across all ranks
    /// (elementwise maximum so provisioning satisfies every rank).
    pub fn demands(&self, rows: usize) -> Vec<RowDemand> {
        match &self.ranks {
            PerRank::Single(state) => state.demands(rows),
            PerRank::Multi(states) => merge_demands(states.iter().map(|s| s.demands(rows))),
        }
    }

    pub fn blocked_tails(&self) -> Vec<HistoryDomainId> {
        match &self.ranks {
            PerRank::Single(state) => state.blocked_tails(),
            PerRank::Multi(states) => {
                let mut blocked = Vec::new();
                for state in states {
                    for domain in state.blocked_tails() {
                        if !blocked.contains(&domain) {
                            blocked.push(domain);
                        }
                    }
                }
                blocked.sort_unstable();
                blocked
            }
        }
    }

    pub fn relocation_demands(&self) -> Vec<RowDemand> {
        let first = self.ranks.first();
        self.blocked_tails()
            .into_iter()
            .map(|domain| RowDemand {
                domain,
                rows: first.snapshot.store.history_page_rows(domain),
            })
            .collect()
    }

    pub fn checkpoint(&self) -> MeshCheckpoint {
        MeshCheckpoint {
            ranks: self.ranks.map_ref(SequenceState::checkpoint),
            placement: self.placement.clone(),
            committed_tokens: self.committed_tokens.clone(),
            request_hooks: self
                .request_id
                .as_ref()
                .map(|lease| Rc::clone(&lease.hooks)),
        }
    }

    /// Close this sequence, releasing every rank's row and bank claims.
    pub fn close(self) {
        drop(self);
    }
}

/// Bound transactional update handle created by
/// [`MeshSequenceState::begin_transaction`].
///
/// Retains the bound caller sequence and owns the paired `on_merge` +
/// ephemeral-lease disarm atomically on [`Self::commit`].
pub struct MeshTransaction {
    caller: MeshSequenceState,
}

impl MeshTransaction {
    /// Atomically merge `work`'s ephemeral request history into the bound
    /// caller's logical request ID, disarm `work`'s ephemeral lease, transfer
    /// the caller's live lease onto `work`, drop the superseded caller state,
    /// and return `work` owning the caller's logical request ID.
    pub fn commit(mut self, mut work: MeshSequenceState) -> MeshSequenceState {
        assert!(
            Rc::ptr_eq(&self.caller.placement, &work.placement),
            "MeshTransaction::commit requires working sequence from the same MeshStateStore"
        );
        if let (Some(work_lease), Some(caller_lease)) =
            (&work.request_id, &self.caller.request_id)
        {
            (work_lease.hooks.on_merge)(work_lease.id, caller_lease.id);
            work_lease.disarm();
        }
        std::mem::swap(&mut self.caller.request_id, &mut work.request_id);
        drop(self);
        work
    }

    /// Abort the transaction, retiring `failed_work`'s ephemeral request lease
    /// and returning the bound caller sequence 100% untouched.
    pub fn abort(self, failed_work: MeshSequenceState) -> MeshSequenceState {
        drop(failed_work);
        self.caller
    }
}

fn merge_demands(mut iter: impl Iterator<Item = Vec<RowDemand>>) -> Vec<RowDemand> {
    let Some(mut merged) = iter.next() else {
        return Vec::new();
    };
    for demands in iter {
        for (acc, demand) in merged.iter_mut().zip(demands) {
            debug_assert_eq!(acc.domain, demand.domain);
            acc.rows = acc.rows.max(demand.rows);
        }
    }
    merged
}

/// One logical frozen checkpoint spanning all `P >= 1` ranks.
pub struct MeshCheckpoint {
    ranks: PerRank<StateCheckpoint>,
    placement: Rc<MeshPlacement>,
    committed_tokens: Vec<u64>,
    request_hooks: Option<Rc<RequestLifecycleHooks>>,
}

impl MeshCheckpoint {
    pub fn rank_count(&self) -> usize {
        self.ranks.len()
    }

    pub fn position(&self) -> usize {
        self.ranks.first().position()
    }

    pub fn fork(&self) -> MeshSequenceState {
        MeshSequenceState {
            ranks: self.ranks.map_ref(StateCheckpoint::fork),
            placement: self.placement.clone(),
            committed_tokens: self.committed_tokens.clone(),
            request_id: RequestLease::new_if_needed(self.request_hooks.as_ref()),
        }
    }

    pub fn can_fork_interior_at(&self, position: usize) -> bool {
        self.ranks
            .as_slice()
            .iter()
            .all(|checkpoint| checkpoint.can_fork_interior_at(position))
    }

    pub fn fork_at(&self, position: usize) -> Result<MeshSequenceState, String> {
        let prefix_len = position.min(self.committed_tokens.len());
        let committed_tokens = self.committed_tokens[..prefix_len].to_vec();
        match &self.ranks {
            PerRank::Single(checkpoint) => Ok(MeshSequenceState {
                ranks: PerRank::Single(checkpoint.fork_at(position)?),
                placement: self.placement.clone(),
                committed_tokens,
                request_id: RequestLease::new_if_needed(self.request_hooks.as_ref()),
            }),
            PerRank::Multi(checkpoints) => {
                if position != checkpoints[0].position() && !self.can_fork_interior_at(position) {
                    return Err(format!(
                        "checkpoint at position {} cannot fork at interior position {position}",
                        checkpoints[0].position()
                    ));
                }
                let mut forked = Vec::with_capacity(checkpoints.len());
                for checkpoint in checkpoints {
                    forked.push(checkpoint.fork_at(position)?);
                }
                Ok(MeshSequenceState {
                    ranks: PerRank::Multi(forked),
                    placement: self.placement.clone(),
                    committed_tokens,
                    request_id: RequestLease::new_if_needed(self.request_hooks.as_ref()),
                })
            }
        }
    }
}

/// Resolution of committing a [`MeshOwnedAdvance`] across all `P >= 1` ranks.
pub enum MeshAdvanceResolution {
    Aborted(MeshSequenceState),
    Committed(MeshSequenceState),
}

/// One logical tentative advance spanning all `P >= 1` ranks, carrying the
/// bound [`MeshPlacement`] from reservation through commit.
pub struct MeshOwnedAdvance {
    ranks: PerRank<OwnedStateAdvance>,
    placement: Rc<MeshPlacement>,
    committed_tokens: Vec<u64>,
    request_id: Option<Rc<RequestLease>>,
}

impl MeshOwnedAdvance {
    /// Stable logical request ID carried by this tentative advance (`0` when
    /// request lifecycle hooks are uninstalled).
    pub fn request_id(&self) -> u64 {
        self.request_id.as_ref().map_or(0, |lease| lease.id)
    }

    /// Prepare an advance of `(committed, acceptable, front)` rows across all
    /// ranks. Atomic across ranks: failure on rank `p` aborts ranks `0..p`
    /// before returning `Err` with the original unchanged [`MeshSequenceState`].
    fn begin_rows(
        state: MeshSequenceState,
        committed: usize,
        acceptable: usize,
        front: usize,
    ) -> Result<Self, (MeshSequenceState, Error)> {
        let MeshSequenceState {
            ranks,
            placement,
            committed_tokens,
            request_id,
        } = state;
        match ranks {
            PerRank::Single(single) => {
                match OwnedStateAdvance::begin_rows(single, committed, acceptable, front) {
                    Ok(advance) => Ok(Self {
                        ranks: PerRank::Single(advance),
                        placement,
                        committed_tokens,
                        request_id,
                    }),
                    Err((single, error)) => Err((
                        MeshSequenceState {
                            ranks: PerRank::Single(single),
                            placement,
                            committed_tokens,
                            request_id,
                        },
                        error,
                    )),
                }
            }
            PerRank::Multi(states) => {
                let total = states.len();
                debug_assert_eq!(total, placement.rank_count());
                let mut prepared = Vec::with_capacity(total);
                let mut iter = states.into_iter();
                while let Some(rank_state) = iter.next() {
                    match OwnedStateAdvance::begin_rows(rank_state, committed, acceptable, front) {
                        Ok(advance) => prepared.push(advance),
                        Err((failed_state, error)) => {
                            let mut recovered = Vec::with_capacity(total);
                            for advance in prepared {
                                recovered.push(advance.abort());
                            }
                            recovered.push(failed_state);
                            recovered.extend(iter);
                            return Err((
                                MeshSequenceState {
                                    ranks: PerRank::Multi(recovered),
                                    placement,
                                    committed_tokens,
                                    request_id,
                                },
                                error,
                            ));
                        }
                    }
                }
                Ok(Self {
                    ranks: PerRank::Multi(prepared),
                    placement,
                    committed_tokens,
                    request_id,
                })
            }
        }
    }

    /// Trailing up to `max_context` committed tokens for `Operator::NGramInput`
    /// prior to this tentative advance.
    pub fn recent_ngram_tokens(&self, max_context: usize) -> &[u64] {
        let start = self.committed_tokens.len().saturating_sub(max_context);
        &self.committed_tokens[start..]
    }

    pub fn rank(&self, rank: usize) -> Option<&OwnedStateAdvance> {
        self.ranks.get(rank)
    }

    fn belongs_to(&self, store: &MeshStateStore) -> bool {
        if !Rc::ptr_eq(&self.placement, &store.placement) {
            return false;
        }
        let advances = self.ranks.as_slice();
        let stores = store.ranks.as_slice();
        advances.len() == stores.len()
            && advances
                .iter()
                .zip(stores)
                .all(|(advance, bindings)| advance.belongs_to(&bindings.store))
    }

    fn rows(&self) -> usize {
        self.ranks.first().rows()
    }

    pub fn bindings(&self, rank: usize) -> OwnedAdvanceBindings<'_> {
        self.ranks
            .get(rank)
            .expect("rank index within mesh rank count")
            .bindings()
    }

    fn abort(self) -> MeshSequenceState {
        let Self {
            ranks,
            placement,
            committed_tokens,
            request_id,
        } = self;
        MeshSequenceState {
            ranks: ranks.map(OwnedStateAdvance::abort),
            placement,
            committed_tokens,
            request_id,
        }
    }

    fn commit_all(self) -> Result<MeshAdvanceResolution, (MeshSequenceState, Error)> {
        let rows = self.rows();
        self.commit(rows)
    }

    fn commit(
        self,
        accepted: usize,
    ) -> Result<MeshAdvanceResolution, (MeshSequenceState, Error)> {
        let Self {
            ranks,
            placement,
            committed_tokens,
            request_id,
        } = self;
        match ranks {
            PerRank::Single(advance) => match advance.commit(accepted) {
                Ok(OwnedAdvanceResolution::Aborted(state)) => {
                    Ok(MeshAdvanceResolution::Aborted(MeshSequenceState {
                        ranks: PerRank::Single(state),
                        placement,
                        committed_tokens,
                        request_id,
                    }))
                }
                Ok(OwnedAdvanceResolution::Committed(state)) => {
                    Ok(MeshAdvanceResolution::Committed(MeshSequenceState {
                        ranks: PerRank::Single(state),
                        placement,
                        committed_tokens,
                        request_id,
                    }))
                }
                Err((state, error)) => Err((
                    MeshSequenceState {
                        ranks: PerRank::Single(state),
                        placement,
                        committed_tokens,
                        request_id,
                    },
                    error,
                )),
            },
            PerRank::Multi(mut advances) => {
                debug_assert_eq!(advances.len(), placement.rank_count());
                if accepted == 0 {
                    let states = advances
                        .into_iter()
                        .map(OwnedStateAdvance::abort)
                        .collect();
                    return Ok(MeshAdvanceResolution::Aborted(MeshSequenceState {
                        ranks: PerRank::Multi(states),
                        placement,
                        committed_tokens,
                        request_id,
                    }));
                }
                // Commit rank 0 first: because every rank shares identical
                // `count`, `committed`, `acceptable`, and
                // `has_recurrent_components`, any invalid `accepted` fails on
                // rank 0 before any rank mutates, allowing clean abort of
                // ranks `1..P`.
                let mut iter = advances.drain(..);
                let first = iter.next().expect("Multi has >= 2 ranks");
                let first_state = match first.commit(accepted) {
                    Ok(OwnedAdvanceResolution::Committed(state)) => state,
                    Ok(OwnedAdvanceResolution::Aborted(_)) => {
                        unreachable!("accepted > 0 never resolves to Aborted")
                    }
                    Err((state, error)) => {
                        let mut recovered = Vec::with_capacity(1 + iter.len());
                        recovered.push(state);
                        for remaining in iter {
                            recovered.push(remaining.abort());
                        }
                        return Err((
                            MeshSequenceState {
                                ranks: PerRank::Multi(recovered),
                                placement,
                                committed_tokens,
                                request_id,
                            },
                            error,
                        ));
                    }
                };
                let mut committed = Vec::with_capacity(1 + iter.len());
                committed.push(first_state);
                for advance in iter {
                    match advance.commit(accepted) {
                        Ok(OwnedAdvanceResolution::Committed(state)) => committed.push(state),
                        Ok(OwnedAdvanceResolution::Aborted(_)) => {
                            unreachable!("accepted > 0 never resolves to Aborted")
                        }
                        Err((_, error)) => {
                            panic!(
                                "invariant violated: rank commit disagreed with rank 0 after mesh validation: {error}"
                            );
                        }
                    }
                }
                debug_assert!({
                    let stores: Vec<&Rc<StateStore>> =
                        committed.iter().map(|s| &s.snapshot.store).collect();
                    placement.verify_store_order(&stores)
                });
                Ok(MeshAdvanceResolution::Committed(MeshSequenceState {
                    ranks: PerRank::Multi(committed),
                    placement,
                    committed_tokens,
                    request_id,
                }))
            }
        }
    }
}

/// Per-rank state of one multi-chunk prompt-group chain: chunk 0 is an
/// [`OwnedStateAdvance`] and chunks `1..K` are [`OwnedChainedAdvance`]s
/// alternating two recurrent banks.
struct RankChainAdvance {
    first: OwnedStateAdvance,
    rest: Vec<OwnedChainedAdvance>,
}

impl RankChainAdvance {
    fn begin(state: SequenceState, chunk_lens: &[usize]) -> Result<Self, (SequenceState, Error)> {
        let first = OwnedStateAdvance::begin_rows(state, chunk_lens[0], 0, 0)?;
        let mut rest: Vec<OwnedChainedAdvance> =
            Vec::with_capacity(chunk_lens.len().saturating_sub(1));
        for &len in &chunk_lens[1..] {
            let next = match rest.last() {
                None => first.chained(len),
                Some(prev) => prev.chained(len),
            };
            match next {
                Ok(chunk) => rest.push(chunk),
                Err(error) => {
                    drop(rest);
                    return Err((first.abort(), error));
                }
            }
        }
        Ok(Self { first, rest })
    }

    fn bindings(&self, chunk: usize) -> OwnedAdvanceBindings<'_> {
        if chunk == 0 {
            self.first.bindings()
        } else {
            self.rest[chunk - 1].advance.bindings()
        }
    }

    fn visible_ranges(
        &self,
        chunk: usize,
        domain: HistoryDomainId,
        from: usize,
    ) -> Vec<(usize, usize)> {
        if chunk == 0 {
            self.first.visible_ranges(domain, from)
        } else {
            self.rest[chunk - 1].advance.visible_ranges(domain, from)
        }
    }

    fn domain_span_count(&self, chunk: usize, domain: HistoryDomainId) -> usize {
        if chunk == 0 {
            self.first.domain_span_count(domain)
        } else {
            self.rest[chunk - 1].advance.domain_span_count(domain)
        }
    }

    fn belongs_to(&self, store: &Rc<StateStore>) -> bool {
        self.first.belongs_to(store)
    }

    fn abort(self) -> SequenceState {
        let Self { first, rest } = self;
        drop(rest);
        first.abort()
    }

    fn commit(self) -> SequenceState {
        let Self { first, rest } = self;
        let mut chain = OwnedChainAdvance::begin(first)
            .unwrap_or_else(|(_, e)| panic!("invariant violated: RankChainAdvance first chunk is uncommitted: {e}"));
        for chunk in rest {
            chain
                .join(chunk)
                .unwrap_or_else(|(_, e)| panic!("invariant violated: RankChainAdvance chunk join failed: {e}"));
        }
        chain.commit()
    }
}

/// One logical multi-chunk prompt-group chain spanning all `P >= 1` ranks.
///
/// Wraps each rank's [`OwnedStateAdvance`] + [`OwnedChainedAdvance`]s so
/// `ShardedMeshExecutor` can execute `K` prompt chunks layer-major (sweeping
/// streamed experts once across all `K` chunks) while alternating two recurrent
/// banks and committing or aborting all `K` chunks atomically across all `P`
/// ranks.
pub struct MeshChainAdvance {
    ranks: PerRank<RankChainAdvance>,
    placement: Rc<MeshPlacement>,
    committed_tokens: Vec<u64>,
    request_id: Option<Rc<RequestLease>>,
    base_position: usize,
    chunk_lens: Vec<usize>,
    chunk_offsets: Vec<usize>,
}

impl MeshChainAdvance {
    /// Stable logical request ID carried by this chain (`0` when request
    /// lifecycle hooks are uninstalled).
    pub fn request_id(&self) -> u64 {
        self.request_id.as_ref().map_or(0, |lease| lease.id)
    }

    /// Number of chained chunks (`>= 1`).
    pub fn len(&self) -> usize {
        self.chunk_lens.len()
    }

    /// Whether the chain has zero chunks (always `false` for constructed chains).
    pub fn is_empty(&self) -> bool {
        self.chunk_lens.is_empty()
    }

    /// Starting sequence position of `chunk` (`0..self.len()`).
    pub fn chunk_position(&self, chunk: usize) -> usize {
        self.base_position + self.chunk_offsets[chunk]
    }

    /// Token offset within the chain's concatenated token slice for `chunk`.
    pub fn chunk_offset(&self, chunk: usize) -> usize {
        self.chunk_offsets[chunk]
    }

    /// Token count of `chunk`.
    pub fn chunk_len(&self, chunk: usize) -> usize {
        self.chunk_lens[chunk]
    }

    /// Trailing up to `max_context` committed tokens prior to this chain.
    pub fn recent_ngram_tokens(&self, max_context: usize) -> &[u64] {
        let start = self.committed_tokens.len().saturating_sub(max_context);
        &self.committed_tokens[start..]
    }

    /// Advance bindings for `(chunk, rank)`.
    pub fn bindings(&self, chunk: usize, rank: usize) -> OwnedAdvanceBindings<'_> {
        self.ranks
            .get(rank)
            .expect("rank index within mesh rank count")
            .bindings(chunk)
    }

    /// Visible history ranges for `(chunk, rank, domain)` starting at `from`.
    pub fn visible_ranges(
        &self,
        chunk: usize,
        rank: usize,
        domain: HistoryDomainId,
        from: usize,
    ) -> Vec<(usize, usize)> {
        self.ranks
            .get(rank)
            .expect("rank index within mesh rank count")
            .visible_ranges(chunk, domain, from)
    }

    /// Span count of `domain`'s visible history for `(chunk, rank)`.
    pub fn domain_span_count(
        &self,
        chunk: usize,
        rank: usize,
        domain: HistoryDomainId,
    ) -> usize {
        self.ranks
            .get(rank)
            .expect("rank index within mesh rank count")
            .domain_span_count(chunk, domain)
    }

    fn begin(
        state: MeshSequenceState,
        chunk_lens: &[usize],
    ) -> Result<Self, (MeshSequenceState, Error)> {
        if chunk_lens.is_empty() || chunk_lens.contains(&0) {
            return Err((
                state,
                Error::Request("chain advance requires at least one non-empty chunk".into()),
            ));
        }
        let base_position = state.position();
        let mut chunk_offsets = Vec::with_capacity(chunk_lens.len());
        let mut off = 0usize;
        for &len in chunk_lens {
            chunk_offsets.push(off);
            off = off.saturating_add(len);
        }
        let MeshSequenceState {
            ranks,
            placement,
            committed_tokens,
            request_id,
        } = state;
        match ranks {
            PerRank::Single(single) => match RankChainAdvance::begin(single, chunk_lens) {
                Ok(chain) => Ok(Self {
                    ranks: PerRank::Single(chain),
                    placement,
                    committed_tokens,
                    request_id,
                    base_position,
                    chunk_lens: chunk_lens.to_vec(),
                    chunk_offsets,
                }),
                Err((single, error)) => Err((
                    MeshSequenceState {
                        ranks: PerRank::Single(single),
                        placement,
                        committed_tokens,
                        request_id,
                    },
                    error,
                )),
            },
            PerRank::Multi(states) => {
                let total = states.len();
                debug_assert_eq!(total, placement.rank_count());
                let mut prepared = Vec::with_capacity(total);
                let mut iter = states.into_iter();
                while let Some(rank_state) = iter.next() {
                    match RankChainAdvance::begin(rank_state, chunk_lens) {
                        Ok(chain) => prepared.push(chain),
                        Err((failed_state, error)) => {
                            let mut recovered = Vec::with_capacity(total);
                            for chain in prepared {
                                recovered.push(chain.abort());
                            }
                            recovered.push(failed_state);
                            recovered.extend(iter);
                            return Err((
                                MeshSequenceState {
                                    ranks: PerRank::Multi(recovered),
                                    placement,
                                    committed_tokens,
                                    request_id,
                                },
                                error,
                            ));
                        }
                    }
                }
                Ok(Self {
                    ranks: PerRank::Multi(prepared),
                    placement,
                    committed_tokens,
                    request_id,
                    base_position,
                    chunk_lens: chunk_lens.to_vec(),
                    chunk_offsets,
                })
            }
        }
    }

    fn belongs_to(&self, store: &MeshStateStore) -> bool {
        if !Rc::ptr_eq(&self.placement, &store.placement) {
            return false;
        }
        let chains = self.ranks.as_slice();
        let stores = store.ranks.as_slice();
        chains.len() == stores.len()
            && chains
                .iter()
                .zip(stores)
                .all(|(chain, bindings)| chain.belongs_to(&bindings.store))
    }

    fn abort(self) -> MeshSequenceState {
        let Self {
            ranks,
            placement,
            committed_tokens,
            request_id,
            ..
        } = self;
        MeshSequenceState {
            ranks: ranks.map(RankChainAdvance::abort),
            placement,
            committed_tokens,
            request_id,
        }
    }

    fn commit_all(self) -> MeshSequenceState {
        let Self {
            ranks,
            placement,
            committed_tokens,
            request_id,
            ..
        } = self;
        MeshSequenceState {
            ranks: ranks.map(RankChainAdvance::commit),
            placement,
            committed_tokens,
            request_id,
        }
    }
}

/// One logical tail-page relocation spanning all `P >= 1` ranks.
pub struct MeshOwnedTailRelocation {
    ranks: PerRank<OwnedTailRelocation>,
    placement: Rc<MeshPlacement>,
    committed_tokens: Vec<u64>,
    request_id: Option<Rc<RequestLease>>,
}

impl MeshOwnedTailRelocation {
    /// Prepare tail relocation of `domain` across all `P` ranks atomically.
    /// If rank `p` fails (e.g. no free page), ranks `0..p` abort and the
    /// unchanged [`MeshSequenceState`] is returned.
    pub fn prepare(
        state: MeshSequenceState,
        domain: HistoryDomainId,
    ) -> Result<Self, (MeshSequenceState, Error)> {
        let MeshSequenceState {
            ranks,
            placement,
            committed_tokens,
            request_id,
        } = state;
        match ranks {
            PerRank::Single(single) => match OwnedTailRelocation::prepare(single, domain) {
                Ok(relocation) => Ok(Self {
                    ranks: PerRank::Single(relocation),
                    placement,
                    committed_tokens,
                    request_id,
                }),
                Err((single, error)) => Err((
                    MeshSequenceState {
                        ranks: PerRank::Single(single),
                        placement,
                        committed_tokens,
                        request_id,
                    },
                    error,
                )),
            },
            PerRank::Multi(states) => {
                let total = states.len();
                let mut prepared = Vec::with_capacity(total);
                let mut iter = states.into_iter();
                while let Some(rank_state) = iter.next() {
                    match OwnedTailRelocation::prepare(rank_state, domain) {
                        Ok(relocation) => prepared.push(relocation),
                        Err((failed_state, error)) => {
                            let mut recovered = Vec::with_capacity(total);
                            for relocation in prepared {
                                recovered.push(relocation.abort());
                            }
                            recovered.push(failed_state);
                            recovered.extend(iter);
                            return Err((
                                MeshSequenceState {
                                    ranks: PerRank::Multi(recovered),
                                    placement,
                                    committed_tokens,
                                    request_id,
                                },
                                error,
                            ));
                        }
                    }
                }
                Ok(Self {
                    ranks: PerRank::Multi(prepared),
                    placement,
                    committed_tokens,
                    request_id,
                })
            }
        }
    }

    pub fn copy(&self, rank: usize) -> &StoreCopy {
        self.ranks
            .get(rank)
            .expect("rank index within mesh rank count")
            .copy()
    }

    pub fn commit(self) -> MeshSequenceState {
        let Self {
            ranks,
            placement,
            committed_tokens,
            request_id,
        } = self;
        MeshSequenceState {
            ranks: ranks.map(OwnedTailRelocation::commit),
            placement,
            committed_tokens,
            request_id,
        }
    }

    pub fn abort(self) -> MeshSequenceState {
        let Self {
            ranks,
            placement,
            committed_tokens,
            request_id,
        } = self;
        MeshSequenceState {
            ranks: ranks.map(OwnedTailRelocation::abort),
            placement,
            committed_tokens,
            request_id,
        }
    }
}
