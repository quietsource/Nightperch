//! The prefix cache: resumable states keyed by the input path they consumed.
//!
//! Every entry is one resume state at the end of a path: the tokens up to its
//! position and the media identities conditioned on them. The cache alone
//! decides whether a request may resume from an entry; a [`PrefixHit`] exists
//! only when the entry's path is a prefix of the request's path at an exact
//! boundary, so nothing downstream re-checks it. Entries on one path share
//! their physical prefix (the state store references rows, not copies).
//!
//! One cache belongs to one loaded model, so artifact, tokenizer and state
//! codec are fixed for every path it holds.
//!
//! The cache bounds the entry count, holds entries only while the state
//! every holder occupies stays within the state the memory plan charges its
//! workload (measured by the owner, see
//! [`PrefixCache::release_beyond_workload`]), and supplies victim identity:
//! the entry worth least, never one in submitted use. An entry is worth the
//! prefill its hits save (`PrefixCache::worth`): the tokens it holds
//! beyond the next shorter entry a hit would fall back to, times the chance a
//! request hits it, estimated from this cache's own lookups. Every entry's
//! marginal state is the same (`ResourcePlan::retained_entry_bytes`), so
//! the least valuable entry is also the least valuable per byte. What an
//! eviction releases is Seismic's charge, observed by the memory heap after
//! the entry's state drops.
use perchcore_executor::ResourcePlan;
use perchcore_family_contracts::{InputLayout, InputSpan, PromptCoordinates, TokenId};
use perchcore_generation::{Generation, MethodCheckpoint, MethodChoice};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::sync::Arc;

pub const MIN_PREFIX_HIT: usize = 64;

/// The fewest rows a planned branch point must save over a request's resume
/// position. A branch point costs a split prefill chunk and a retained
/// recurrent bank; below this the recomputed prefill is cheaper.
pub const MIN_BRANCH_GAIN: usize = 128;

/// Base token stride between periodic interior prefix checkpoints for long
/// prompts whose retained states are endpoint-only (hybrid/recurrent models,
/// sliding-window models, or drafter-coupled states where
/// [`PrefixState::forkable_at`] cannot fork arbitrary interior positions).
/// Rounded up to a multiple of the prompt-group pass token budget
/// (`chunk_rows * prompt_group_places`) so periodic checkpoints land on natural
/// prompt-group pass boundaries without splitting chunks or streamed MoE
/// passes (#532).
pub const PERIODIC_PREFIX_CHECKPOINT_STRIDE: usize = 2048;

/// Pass-aligned periodic interior checkpoint stride
/// (`>= PERIODIC_PREFIX_CHECKPOINT_STRIDE`, exact multiple of `pass_tokens.max(1)`).
///
/// For resident 1-place models (`pass_tokens = 512`), this yields `2048`; for
/// streamed MoE loads whose prompt-group pass chains `pass` chunks
/// (e.g. `8 * 512 = 4096` or `16 * 512 = 8192`), this yields the full pass
/// width (`4096` or `8192`) so periodic checkpoints never split a streamed pass.
pub const fn periodic_checkpoint_stride(pass_tokens: usize) -> usize {
    let pass = if pass_tokens == 0 { 1 } else { pass_tokens };
    let base = if PERIODIC_PREFIX_CHECKPOINT_STRIDE > pass {
        PERIODIC_PREFIX_CHECKPOINT_STRIDE
    } else {
        pass
    };
    base.next_multiple_of(pass)
}

/// Plan periodic interior branch checkpoints along `path` beyond `resumed`
/// at multiples of `stride` from each prefill segment start (`resumed` and any
/// already-planned declared branch points in `(resumed, prompt)`), skipping
/// positions already cached (`holds`), positions inside indivisible media spans
/// (`!path.exact_boundary`), and positions within [`MIN_BRANCH_GAIN`] of a
/// segment boundary (the previous checkpoint, the next declared branch, or the
/// prompt end where `CachePoint::PromptBoundary` sits) (#532).
///
/// Stepping relative to each segment start (`seg_start + k * stride`) rather
/// than absolute token `0` guarantees by construction that a periodic
/// checkpoint never splits a prompt-group pass even after resuming from a
/// non-aligned prior turn or stopping at a declared `cache_point`, while
/// placing checkpoints at `stride, 2*stride, ...` on cold prompts without
/// declared cache points.
pub fn plan_periodic_checkpoints(
    branches: &mut BTreeSet<usize>,
    path: PrefixPath,
    resumed: usize,
    stride: usize,
    holds: impl Fn(usize) -> bool,
) {
    if stride == 0 {
        return;
    }
    let prompt = path.len();
    let existing: Vec<usize> = branches
        .range(resumed.saturating_add(1)..prompt)
        .copied()
        .collect();
    let mut seg_start = resumed;
    for seg_end in existing.into_iter().chain(std::iter::once(prompt)) {
        let upper = seg_end.saturating_sub(MIN_BRANCH_GAIN);
        let Some(mut point) = seg_start.checked_add(stride) else {
            break;
        };
        let mut last = seg_start;
        while point <= upper {
            if point >= MIN_PREFIX_HIT
                && point >= last.saturating_add(MIN_BRANCH_GAIN)
                && path.exact_boundary(point)
                && !holds(point)
            {
                branches.insert(point);
                last = point;
            }
            let Some(next) = point.checked_add(stride) else {
                break;
            };
            point = next;
        }
        seg_start = seg_end;
    }
}

/// Break-even token thresholds for prefix cache hits and branch checkpoints,
/// derived from measured restore/branch overhead and prefill throughput
/// (`ceil(overhead_s * prefill_tokens_per_s)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixThresholds {
    pub min_prefix_hit: usize,
    pub min_branch_gain: usize,
}

impl PrefixThresholds {
    pub const fn default_unmeasured() -> Self {
        Self {
            min_prefix_hit: MIN_PREFIX_HIT,
            min_branch_gain: MIN_BRANCH_GAIN,
        }
    }

    /// Compute exact break-even thresholds from measured checkpoint/restore
    /// overhead seconds and prefill rate (tokens/s).
    pub fn from_measured(
        restore_overhead_s: f64,
        branch_overhead_s: f64,
        prefill_tokens_per_s: f64,
    ) -> Self {
        let to_tokens = |overhead_s: f64, fallback: usize| -> usize {
            if overhead_s.is_finite()
                && prefill_tokens_per_s.is_finite()
                && overhead_s > 0.0
                && prefill_tokens_per_s > 0.0
            {
                (overhead_s * prefill_tokens_per_s).ceil().max(1.0) as usize
            } else {
                fallback
            }
        };
        let min_prefix_hit = to_tokens(restore_overhead_s, MIN_PREFIX_HIT);
        let min_branch_gain = to_tokens(branch_overhead_s, MIN_BRANCH_GAIN).max(min_prefix_hit);
        Self {
            min_prefix_hit,
            min_branch_gain,
        }
    }
}

impl Default for PrefixThresholds {
    fn default() -> Self {
        Self::default_unmeasured()
    }
}

/// Whether a request takes part in the prefix cache (`cache_prompt`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrefixRetention {
    /// The request neither resumes from nor contributes to the cache.
    Transient,
    /// The request resumes from the cache and contributes its caching
    /// points. `cache_points` are prompt positions, each an exact boundary
    /// below the prompt's end, where the host expects later requests to
    /// diverge (the boundary opening the last message): the request
    /// retains a state at each one, so a later request diverging there
    /// resumes from it instead of recomputing the shared prefix.
    /// `user_branch`, when set, marks the opening boundary of the latest
    /// user turn so multi-step tool loops keep that pre-loop fallback
    /// checkpoint spared within the conversation checkpoint budget.
    /// `partition`, when set, confines the request's sharing to requests of
    /// the same partition: it resumes from, waits on, and plans branch points
    /// with no other. Unpartitioned requests share with each other alone.
    Retain {
        cache_points: Vec<usize>,
        #[serde(default)]
        user_branch: Option<usize>,
        #[serde(default)]
        partition: Option<String>,
    },
}

/// Capability of a retained execution state to fork at or before its endpoint.
pub trait PrefixState {
    /// Deepest row `<= bound` at which this state can be forked.
    /// Endpoint matches (`bound >= endpoint`) return `Some(endpoint)`.
    /// Interior forks (`bound < endpoint`) return `Some(pos)` only when the
    /// underlying state supports zero-copy interior truncation at `pos`, or
    /// `None` when the state is endpoint-only (e.g. recurrent/hybrid models
    /// or drafter-coupled states).
    fn forkable_at(&self, bound: usize) -> Option<usize>;
}

impl PrefixState for perchcore_executor::ResumeState {
    fn forkable_at(&self, bound: usize) -> Option<usize> {
        perchcore_executor::ResumeState::forkable_at(self, bound)
    }
}

impl<T: PrefixState> PrefixState for std::rc::Rc<T> {
    fn forkable_at(&self, bound: usize) -> Option<usize> {
        (**self).forkable_at(bound)
    }
}

impl PrefixState for perchcore_state::MeshCheckpoint {
    fn forkable_at(&self, bound: usize) -> Option<usize> {
        let end = self.position();
        if bound >= end {
            return Some(end);
        }
        if bound == 0 {
            return None;
        }
        self.can_fork_interior_at(bound).then_some(bound)
    }
}

/// The most entries the cache holds, and the state the memory plan charges
/// its workload (one conversation at the fit depth with the checkpoints it
/// retains): entries beyond the latest conversation's
/// [`CONVERSATION_CHECKPOINTS`](perchcore_executor::CONVERSATION_CHECKPOINTS)
/// are held only while the state every holder
/// occupies stays within it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixCacheCapacity {
    pub max_entries: usize,
    pub workload_state_bytes: u64,
}

impl PrefixCacheCapacity {
    pub const fn disabled() -> Self {
        Self {
            max_entries: 0,
            workload_state_bytes: 0,
        }
    }

    pub fn from_resource_plan(plan: &ResourcePlan) -> Self {
        let capacity = plan.capacity();
        Self {
            max_entries: capacity.retention_entries,
            workload_state_bytes: capacity.workload_state_bytes,
        }
    }
}

/// The exact numerical prefix identity of a retained state: its tokens,
/// 3-axis rotary coordinates, and every positioned conditioning span before
/// the entry's boundary, within the partition that retained it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefixKey {
    partition: Option<Arc<str>>,
    tokens: Vec<TokenId>,
    coordinates: Vec<[i32; 3]>,
    conditioning: Vec<InputSpan>,
}

impl PrefixKey {
    pub fn position(&self) -> usize {
        self.tokens.len()
    }

    /// Whether `self` is an exact numerical prefix of `longer`.
    fn is_prefix_of(&self, longer: &Self) -> bool {
        let position = self.tokens.len();
        self.partition == longer.partition
            && longer.tokens.starts_with(&self.tokens)
            && longer.coordinates.starts_with(&self.coordinates)
            && longer
                .conditioning
                .iter()
                .take_while(|span| span.start < position)
                .eq(self.conditioning.iter())
    }
}

/// A request's input path: its prompt, then its accepted output, with the
/// numerical rotary coordinates and positioned media conditioning spans owned
/// by its prepared input, the method it generates under, and the partition it
/// shares prefixes within. Derived from the generation that owns them, never
/// stored.
#[derive(Clone, Copy)]
pub struct PrefixPath<'a> {
    partition: Option<&'a Arc<str>>,
    prompt: &'a [TokenId],
    generated: &'a [TokenId],
    layout: &'a InputLayout,
    coordinates: &'a PromptCoordinates,
    method: MethodChoice,
}

impl<'a> PrefixPath<'a> {
    pub fn new(
        partition: Option<&'a Arc<str>>,
        prompt: &'a [TokenId],
        generated: &'a [TokenId],
        layout: &'a InputLayout,
        coordinates: &'a PromptCoordinates,
        method: MethodChoice,
    ) -> Self {
        Self {
            partition,
            prompt,
            generated,
            layout,
            coordinates,
            method,
        }
    }

    pub fn of(generation: &'a Generation) -> Self {
        Self::new(
            generation.prefix_partition(),
            generation.prompt(),
            generation.generated(),
            generation.layout(),
            generation.coordinates(),
            generation.method_choice(),
        )
    }

    pub fn len(&self) -> usize {
        self.prompt.len() + self.generated.len()
    }

    pub fn method(&self) -> MethodChoice {
        self.method
    }

    fn tokens(&self) -> impl Iterator<Item = &'a TokenId> {
        self.prompt.iter().chain(self.generated)
    }

    fn coordinates(&self) -> impl Iterator<Item = [i32; 3]> + 'a {
        let len = self.len();
        let coords = self.coordinates;
        (0..len).map(move |index| {
            coords
                .coordinate_at(index)
                .expect("generation path position lies within logical coordinate range")
        })
    }

    /// Whether `position` is a legal resume point: at most the path length
    /// and not inside an indivisible media span.
    pub fn exact_boundary(&self, position: usize) -> bool {
        position <= self.len() && self.layout.boundary(position)
    }

    /// The positioned conditioning spans before an exact boundary.
    fn conditioning_at(&self, position: usize) -> impl Iterator<Item = &'a InputSpan> {
        self.layout
            .spans()
            .iter()
            .take_while(move |span| span.start < position)
    }

    /// Snapshot the exact numerical prefix identity ending at `position`.
    fn key(&self, position: usize) -> PrefixKey {
        PrefixKey {
            partition: self.partition.cloned(),
            tokens: self.tokens().take(position).copied().collect(),
            coordinates: self.coordinates().take(position).collect(),
            conditioning: self.conditioning_at(position).cloned().collect(),
        }
    }

    /// The deepest exact boundary of this path up to which a retained prefix
    /// key (its tokens, rotary coordinates, and positioned conditioning spans)
    /// is the exact same numerical input, or zero in another partition.
    pub fn shared_boundary(&self, key: &PrefixKey) -> usize {
        self.shared(
            key.partition.as_ref(),
            key.tokens.iter(),
            key.coordinates.iter().copied(),
            &key.conditioning,
            |position| {
                !key.conditioning.iter().any(|span| {
                    span.boundaries == perchcore_family_contracts::BoundaryRule::Indivisible
                        && span.start < position
                        && position < span.end
                })
            },
        )
    }

    /// [`Self::shared_boundary`] with a live request's prompt, the part of
    /// its path it can cache at a branch point.
    pub fn shared_with_prompt_of(&self, live: PrefixPath) -> usize {
        self.shared(
            live.partition,
            live.prompt.iter(),
            live.coordinates.coordinates().iter().copied(),
            live.layout.spans(),
            |position| live.layout.boundary(position),
        )
    }

    fn shared<'b>(
        &self,
        other_partition: Option<&Arc<str>>,
        tokens: impl Iterator<Item = &'b TokenId>,
        coordinates: impl Iterator<Item = [i32; 3]>,
        other_spans: &[InputSpan],
        other_boundary: impl Fn(usize) -> bool,
    ) -> usize {
        // Lookup, branch planning and a live peer's in-flight prefill read the
        // shared prefix from here; retention's deduplication (key equality)
        // and valuation (`PrefixKey::is_prefix_of`) compare the partition
        // themselves.
        if self.partition != other_partition {
            return 0;
        }
        // Conditioning spans are ordered by `start`, so `conditioning_at(p) ==
        // other_conditioning(p)` holds iff `p <= cond_limit`, where `cond_limit`
        // is the start of the first diverging span (or unbounded when identical).
        let mut cond_limit = usize::MAX;
        let mut left_spans = self.layout.spans().iter();
        let mut right_spans = other_spans.iter();
        loop {
            match (left_spans.next(), right_spans.next()) {
                (Some(left), Some(right)) if left == right => {}
                (Some(left), Some(right)) => {
                    cond_limit = left.start.min(right.start);
                    break;
                }
                (Some(left), None) => {
                    cond_limit = left.start;
                    break;
                }
                (None, Some(right)) => {
                    cond_limit = right.start;
                    break;
                }
                (None, None) => break,
            }
        }
        let common = self
            .tokens()
            .zip(self.coordinates())
            .zip(tokens.zip(coordinates))
            .take(cond_limit)
            .take_while(|((left_tok, left_coord), (right_tok, right_coord))| {
                left_tok == right_tok && left_coord == right_coord
            })
            .count();
        (0..=common)
            .rev()
            .find(|&position| self.exact_boundary(position) && other_boundary(position))
            .unwrap_or(0)
    }
}

/// Which caching point an entry was retained at (scheduler policy).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CachePoint {
    /// A planned branch point or declared cache point inside the prompt.
    Branch,
    /// The opening boundary of the latest user turn, spared across
    /// multi-step tool loops within the conversation checkpoint budget.
    UserBranch,
    /// The prompt one row before its end.
    PromptBoundary,
    /// A finished request's whole path, or a cancelled one's as far as its
    /// state was computed: the conversation's latest state.
    Terminal,
}

/// A match produced by [`PrefixCache::lookup`]: the entry's path is a prefix
/// A matched cached prefix entry and the position on the queried path at which
/// the caller resumes. Borrows the entry directly from [`PrefixCache`], making
/// it impossible to hold a hit across a cache mutation or eviction.
pub struct PrefixHit<'a, S> {
    entry: &'a CachedPrefix<S>,
    position: usize,
}

impl<'a, S> PrefixHit<'a, S> {
    pub const fn id(&self) -> u64 {
        self.entry.id
    }

    pub const fn position(&self) -> usize {
        self.position
    }

    pub const fn state(&self) -> &'a S {
        &self.entry.state
    }

    pub const fn method(&self) -> &'a MethodCheckpoint {
        &self.entry.method
    }
}

/// Result of [`PrefixCache::retain`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetainOutcome {
    /// The cache is disabled or full of submitted entries; nothing was cached.
    Skipped,
    /// An identical subsuming entry was already cached and its recency was refreshed.
    Refreshed(u64),
    /// A new entry was inserted with this identity.
    Inserted(u64),
}

impl RetainOutcome {
    pub const fn inserted(self) -> bool {
        matches!(self, Self::Inserted(_))
    }

    pub const fn id(self) -> Option<u64> {
        match self {
            Self::Skipped => None,
            Self::Refreshed(id) | Self::Inserted(id) => Some(id),
        }
    }
}

pub struct CachedPrefix<S> {
    id: u64,
    point: CachePoint,
    state: S,
    method: MethodCheckpoint,
    key: PrefixKey,
    /// Entry ID of the deepest shorter prefix entry under the same method at
    /// depth >= [`MIN_PREFIX_HIT`] that a hit on this path would fall back to.
    fallback_id: Option<u64>,
    /// Cached tokens this entry saves beyond its fallback entry. Maintained on
    /// every insertion and removal in [`PrefixCache::entries`].
    saved_tokens: usize,
    last_use: u64,
    submitted: usize,
    /// The cache's lookups when the entry was retained, and the lookups
    /// since that hit it: what its hit chance is estimated from.
    lookups_at_retain: u64,
    hits: u64,
    /// Set when a failed request invalidated this entry while another flight
    /// still held a submitted reference (`submitted > 0`). Tainted entries are
    /// invisible to lookups/checkpoints and removed as soon as `submitted`
    /// reaches zero.
    tainted: bool,
}

impl<S> CachedPrefix<S> {
    pub const fn id(&self) -> u64 {
        self.id
    }

    pub const fn state(&self) -> &S {
        &self.state
    }

    pub const fn method(&self) -> &MethodCheckpoint {
        &self.method
    }

    pub fn position(&self) -> usize {
        self.key.position()
    }
}

/// Thread-confined prefix cache. States are owned by the cache; a hit only
/// borrows the entry while the executor forks its numerical state and the
/// generation restores the owned method checkpoint.
pub struct PrefixCache<S> {
    capacity: PrefixCacheCapacity,
    thresholds: PrefixThresholds,
    clock: u64,
    next_id: u64,
    /// Every lookup the cache answered, hit or miss.
    lookups: u64,
    entries: Vec<CachedPrefix<S>>,
    /// Cached IDs of [`Self::conversation_checkpoints`] (at most 3),
    /// recomputed only on `push_entry`, `remove_entry`, and `evict_all`.
    checkpoints: [u64; 3],
    checkpoints_len: usize,
}

impl<S> PrefixCache<S> {
    pub const fn new(capacity: PrefixCacheCapacity) -> Self {
        Self::with_thresholds(capacity, PrefixThresholds::default_unmeasured())
    }

    pub const fn with_thresholds(capacity: PrefixCacheCapacity, thresholds: PrefixThresholds) -> Self {
        Self {
            capacity,
            thresholds,
            clock: 0,
            next_id: 1,
            lookups: 0,
            entries: Vec::new(),
            checkpoints: [0; 3],
            checkpoints_len: 0,
        }
    }

    pub const fn thresholds(&self) -> PrefixThresholds {
        self.thresholds
    }

    pub fn set_thresholds(&mut self, thresholds: PrefixThresholds) {
        self.thresholds = thresholds;
    }

    pub const fn max_entries(&self) -> usize {
        self.capacity.max_entries
    }

    pub const fn workload_state_bytes(&self) -> u64 {
        self.capacity.workload_state_bytes
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }
}

impl<S: PrefixState> PrefixCache<S> {
    /// The deepest entry whose path shares a forkable prefix with `path`,
    /// retained under the method `path` generates under (a request drafting
    /// without media and one generating plainly beside it never share a
    /// drafter history), whose drafter entered no successor of its rows but
    /// `path`'s own (`MethodCheckpoint::resumes`). For pure causal KV models
    /// running `Plain`, an entry deeper than the LCP may also be forked at
    /// the deepest interior boundary `<= LCP` its state supports
    /// (`PrefixState::forkable_at`). Entries in submitted use are hits too:
    /// every hit forks shared claims. Only positions below `bound` qualify:
    /// a resumed request must still compute the row it samples from.
    pub fn lookup(&mut self, path: PrefixPath, bound: usize) -> Result<Option<PrefixHit<'_, S>>, String> {
        self.lookups = self
            .lookups
            .checked_add(1)
            .ok_or("prefix cache lookup count exhausted")?;
        let Some((index, position)) = self.best(path, bound) else {
            return Ok(None);
        };
        let last_use = self.tick()?;
        let entry = &mut self.entries[index];
        entry.last_use = last_use;
        entry.hits += 1;
        Ok(Some(PrefixHit {
            entry: &self.entries[index],
            position,
        }))
    }

    /// Non-mutating lookup returning the best cached entry and resume position
    /// that [`Self::lookup`] would choose, without incrementing `lookups`/`hits`
    /// or refreshing LRU `last_use`.
    pub fn peek(&self, path: PrefixPath, bound: usize) -> Option<(&CachedPrefix<S>, usize)> {
        let (index, position) = self.best(path, bound)?;
        Some((&self.entries[index], position))
    }

    /// The position [`Self::lookup`] would resume `path` at, or zero,
    /// without counting as a use.
    pub fn deepest(&self, path: PrefixPath, bound: usize) -> usize {
        self.best(path, bound).map_or(0, |(_, position)| position)
    }

    /// The entries a live request holds the rows of: the one it resumed
    /// from (`source`) and the deepest one within the `resident` rows of
    /// `path` it holds, which is the entry it retained last once its prefill
    /// passes one. Each costs the cache only a bank while the request lives.
    /// The resumed entry is the prefix the next request sharing it resumes
    /// from, and the deepest is where the request's own continuation (a
    /// conversation's next turn) resumes.
    pub fn held(&self, source: Option<u64>, path: PrefixPath, resident: usize) -> impl Iterator<Item = u64> {
        let deepest = self.best(path, resident + 1).map(|(index, _)| self.entries[index].id);
        source.into_iter().chain(deepest)
    }

    fn best(&self, path: PrefixPath, bound: usize) -> Option<(usize, usize)> {
        let Some(limit) = bound.checked_sub(1) else {
            return None;
        };
        let min_hit = self.thresholds.min_prefix_hit;
        let mut best: Option<(usize, usize, u64)> = None;
        for (index, entry) in self.entries.iter().enumerate() {
            if entry.tainted {
                continue;
            }
            let entry_pos = entry.position();
            if entry_pos < min_hit {
                continue;
            }
            if let Some((_, best_position, best_last_use)) = best {
                if entry_pos < best_position
                    || (entry_pos == best_position && entry.last_use <= best_last_use)
                {
                    continue;
                }
            }
            let lcp = path.shared_boundary(&entry.key);
            let max_pos = lcp.min(limit);
            if max_pos < min_hit {
                continue;
            }
            let position = if entry_pos <= max_pos {
                if !entry
                    .method
                    .resumes(path.method, entry_pos, path.tokens().nth(entry_pos).copied())
                {
                    continue;
                }
                entry_pos
            } else {
                // Interior LCP fork: strictly Plain target-only states whose
                // retained KV/window history supports truncation to `max_pos`.
                // Never clone/relabel a deeper MTP/DFlash checkpoint as Plain.
                if path.method != MethodChoice::Plain || entry.method != MethodCheckpoint::Plain {
                    continue;
                }
                let Some(fork_pos) = entry.state.forkable_at(max_pos) else {
                    continue;
                };
                if fork_pos < min_hit || fork_pos > max_pos || !path.exact_boundary(fork_pos)
                {
                    continue;
                }
                fork_pos
            };
            if best.is_none_or(|(_, best_position, last_use)| {
                position > best_position || (position == best_position && entry.last_use > last_use)
            }) {
                best = Some((index, position, entry.last_use));
            }
        }
        best.map(|(index, position, _)| (index, position))
    }

    /// Whether an entry ends exactly at `position` on `path`, without
    /// counting as a use.
    pub fn holds(&self, path: PrefixPath, position: usize) -> bool {
        self.entries.iter().any(|entry| {
            !entry.tainted
                && entry.position() == position
                && entry.key.partition.as_ref() == path.partition
                && entry
                    .method
                    .resumes(path.method, position, path.tokens().nth(position).copied())
                && path.shared_boundary(&entry.key) == position
        })
    }
}

impl<S> PrefixCache<S> {

    /// The deepest boundary to which `path` shares any cached path, whether
    /// or not an entry ends there.
    pub fn shared_boundary(&self, path: PrefixPath) -> usize {
        self.entries
            .iter()
            .filter(|entry| !entry.tainted)
            .map(|entry| path.shared_boundary(&entry.key))
            .max()
            .unwrap_or(0)
    }

    /// Cache `state` as the prefix of `path` ending at `position`, an exact
    /// boundary. An identical path already cached with a subsuming method
    /// compatibility key is refreshed instead.
    /// Least-recently-used entries without submitted uses are evicted until
    /// the entry count fits its bound; returns whether the state was cached.
    pub fn retain(
        &mut self,
        path: PrefixPath,
        position: usize,
        point: CachePoint,
        state: S,
        method: MethodCheckpoint,
    ) -> Result<RetainOutcome, String> {
        if position == 0 || !path.exact_boundary(position) {
            return Err("a cached prefix must end at an exact boundary of its path".into());
        }
        if self.capacity.max_entries == 0 {
            return Ok(RetainOutcome::Skipped);
        }
        let key = path.key(position);
        let compatibility = method.compatibility();
        if let Some(existing) = self
            .entries
            .iter()
            .position(|entry| {
                !entry.tainted
                    && entry.key == key
                    && entry.method.compatibility().subsumes(compatibility)
            })
        {
            let last_use = self.tick()?;
            let existing_id = self.entries[existing].id;
            self.entries[existing].last_use = last_use;
            if point == CachePoint::UserBranch && self.entries[existing].point == CachePoint::Branch {
                self.entries[existing].point = CachePoint::UserBranch;
                self.refresh_checkpoints();
            }
            return Ok(RetainOutcome::Refreshed(existing_id));
        }
        let last_use = self.tick()?;
        let id = self.next_id;
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or("prefix cache entry identity exhausted")?;
        self.push_entry(CachedPrefix {
            id,
            point,
            state,
            method,
            key,
            fallback_id: None,
            saved_tokens: 0,
            last_use,
            submitted: 0,
            lookups_at_retain: self.lookups,
            hits: 0,
            tainted: false,
        });
        while self.entries.len() > self.capacity.max_entries {
            if !self.evict_one_except(id) {
                if let Some(index) = self.entries.iter().position(|entry| entry.id == id) {
                    self.remove_entry(index);
                }
                return Ok(RetainOutcome::Skipped);
            }
        }
        Ok(RetainOutcome::Inserted(id))
    }

    pub fn begin_submitted(&mut self, id: u64) -> Result<(), String> {
        let entry = self
            .entries
            .iter_mut()
            .find(|entry| entry.id == id)
            .ok_or("prefix cache entry is no longer cached")?;
        entry.submitted = entry
            .submitted
            .checked_add(1)
            .ok_or("prefix cache submitted-use count exhausted")?;
        Ok(())
    }

    pub fn begin_submitted_if_cached(&mut self, id: u64) -> Result<bool, String> {
        if self.entries.iter().all(|entry| entry.id != id) {
            return Ok(false);
        }
        self.begin_submitted(id)?;
        Ok(true)
    }

    pub fn end_submitted(&mut self, id: u64) -> Result<(), String> {
        let index = self
            .entries
            .iter()
            .position(|entry| entry.id == id)
            .ok_or("prefix cache entry is no longer cached")?;
        let entry = &mut self.entries[index];
        entry.submitted = entry
            .submitted
            .checked_sub(1)
            .ok_or("prefix cache entry has no outstanding submitted use")?;
        if entry.submitted == 0 && entry.tainted {
            self.remove_entry(index);
        }
        Ok(())
    }

    /// Invalidate cached entry `id` after a request that produced or resumed
    /// from it failed (for example, non-finite sampling). Unsubmitted entries
    /// are removed immediately; entries with an active flight are marked
    /// tainted so they become invisible immediately and are removed as soon as
    /// `end_submitted` releases the last flight.
    pub fn invalidate(&mut self, id: u64) -> bool {
        let Some(index) = self.entries.iter().position(|entry| entry.id == id) else {
            return false;
        };
        if self.entries[index].submitted == 0 {
            self.remove_entry(index);
        } else if !self.entries[index].tainted {
            self.entries[index].tainted = true;
            self.refresh_checkpoints();
        }
        true
    }

    /// The entry worth least without submitted uses ([`Self::worth`]): the
    /// prefill tokens a hit on it saves and its hits since it was retained,
    /// what the ledger values the prefixes' cache by, since it is the entry
    /// their holder evicts first ([`Self::evict_one`]). None with no such
    /// entry.
    pub fn least_value(&self) -> Option<(u64, u64)> {
        self.victim(|_| true)
            .map(|index| (self.entries[index].saved_tokens as u64, self.entries[index].hits))
    }

    /// Expected prefill tokens saved on the next lookup by the least-valuable
    /// retained entry ([`Self::worth`]): decays unhit entries as subsequent
    /// lookups miss them so stale prefixes yield to `CacheKind::Bank`.
    pub fn least_expected_tokens(&self) -> Option<f64> {
        self.victim(|_| true).map(|index| self.worth(index))
    }

    /// Live per-pool valuation summary of all unsubmitted retained entries:
    /// - `entry_expected_tokens`: minimum marginal expected worth
    ///   `saved_tokens * chance` across unsubmitted entries (prices one
    ///   `RecurrentState` bank).
    /// - `min_history_chance`: minimum subtree-propagated hit probability
    ///   `max_{d in subtree(e)} chance(d)` across unsubmitted entries (prices
    ///   shared `HistoryState` KV rows without diluting them behind short leaf
    ///   checkpoints or stale ancestor checkpoints on an active conversation).
    /// - `total_history_tokens`: sum of `saved_tokens` across unsubmitted entries.
    /// - `min_history_path_tokens`: smallest total `saved_tokens` across
    ///   disjoint unsubmitted root paths (used as the minimum `HistoryState`
    ///   release unit in marginal bank counterfactuals).
    pub fn valuation(&self) -> Option<perchcore_executor::PrefixValuation> {
        let mut nodes: Vec<(u64, usize, Option<u64>, u64, f64)> = self
            .entries
            .iter()
            .filter(|entry| entry.submitted == 0)
            .map(|entry| {
                let lookups = self.lookups - entry.lookups_at_retain;
                let chance = (entry.hits + 1) as f64 / (lookups + 2) as f64;
                (entry.id, entry.position(), entry.fallback_id, entry.saved_tokens as u64, chance)
            })
            .collect();
        if nodes.is_empty() {
            return None;
        }
        // `fallback_id` strictly decreases `position()`, so descending position
        // is a topological order for propagating subtree hit probability upward.
        nodes.sort_by(|a, b| b.1.cmp(&a.1));
        let mut eff_chance: Vec<f64> = nodes.iter().map(|n| n.4).collect();
        let mut entry_expected_tokens = f64::INFINITY;
        let mut total_history_tokens = 0u64;
        for i in 0..nodes.len() {
            let (_, _, fallback_id, saved, chance) = nodes[i];
            entry_expected_tokens = entry_expected_tokens.min(saved as f64 * chance);
            total_history_tokens = total_history_tokens.saturating_add(saved);
            if let Some(fb_id) = fallback_id {
                if let Some(p) = nodes.iter().position(|n| n.0 == fb_id) {
                    if eff_chance[i] > eff_chance[p] {
                        eff_chance[p] = eff_chance[i];
                    }
                }
            }
        }
        let min_history_chance = eff_chance.iter().copied().fold(f64::INFINITY, f64::min);

        let mut root_tokens: Vec<(u64, u64)> = Vec::new();
        for i in 0..nodes.len() {
            let mut cur = i;
            while let Some(fb_id) = nodes[cur].2 {
                if let Some(parent) = nodes.iter().position(|n| n.0 == fb_id) {
                    cur = parent;
                } else {
                    break;
                }
            }
            let root_id = nodes[cur].0;
            let saved = nodes[i].3;
            if let Some((_, sum)) = root_tokens.iter_mut().find(|(id, _)| *id == root_id) {
                *sum = sum.saturating_add(saved);
            } else {
                root_tokens.push((root_id, saved));
            }
        }
        let min_history_path_tokens = root_tokens
            .iter()
            .map(|&(_, sum)| sum)
            .min()
            .unwrap_or(total_history_tokens);

        Some(perchcore_executor::PrefixValuation {
            entry_expected_tokens,
            min_history_chance,
            total_history_tokens,
            min_history_path_tokens,
        })
    }

    /// The ledger took the retained prefixes' cache: drop the entry worth
    /// least without submitted uses, preferring one no live request holds
    /// (`held`, see [`Self::held`]): such an entry's rows are the holders'
    /// own, so dropping it releases only its bank and loses the prefix they
    /// resume from. Returns whether an entry was eligible; the slabs settle
    /// with what the drop released.
    pub fn evict_one(&mut self, held: &BTreeSet<u64>) -> bool {
        self.evict_one_excluding(held, None)
    }

    /// Like [`Self::evict_one`], additionally excluding `protected` from
    /// eviction even as a last-resort fallback. Used while an entry's `Rc`
    /// state is actively pinned on the caller's stack during admission
    /// (`open_state_at`), where removing the entry from the cache cannot
    /// release any physical rows or banks until the caller exits.
    pub fn evict_one_excluding(&mut self, held: &BTreeSet<u64>, protected: Option<u64>) -> bool {
        let eligible = |entry: &CachedPrefix<S>| protected != Some(entry.id);
        let unused = self.victim(|entry| eligible(entry) && !held.contains(&entry.id));
        match unused.or_else(|| self.victim(eligible)) {
            Some(index) => {
                self.remove_entry(index);
                true
            }
            None => false,
        }
    }

    /// Hold cached prefixes within the state the memory plan charges: while
    /// `occupied` (the state every holder occupies, these entries included)
    /// exceeds it, drop the entry worth least without submitted uses,
    /// sparing the
    /// [`CONVERSATION_CHECKPOINTS`](perchcore_executor::CONVERSATION_CHECKPOINTS)
    /// the plan charges the latest
    /// conversation (see [`Self::conversation_checkpoints`]). Returns how
    /// many entries were dropped.
    pub fn release_beyond_workload(&mut self, held: &BTreeSet<u64>, occupied: impl Fn() -> u64) -> usize {
        let mut released = 0;
        while occupied() > self.capacity.workload_state_bytes && self.release_unspared(held) {
            released += 1;
        }
        released
    }

    /// Whether an entry beyond the latest conversation's checkpoints, in no
    /// submitted use and held by no live request, could be released.
    pub fn holds_unspared(&self, held: &BTreeSet<u64>) -> bool {
        self.unspared(held).is_some()
    }

    /// Drop the entry worth least beyond the latest conversation's
    /// checkpoints and in no submitted use: what retained state gives back
    /// before it would make the stores grow past the workload the plan
    /// charges. An entry a live request holds (`held`, see [`Self::held`])
    /// is spared too: its rows are that request's own, so dropping it gives
    /// back only a bank while losing where the request's continuation, or
    /// the next request sharing its prefix, resumes. Returns whether one was
    /// dropped.
    pub fn release_unspared(&mut self, held: &BTreeSet<u64>) -> bool {
        let Some(index) = self.unspared(held) else {
            return false;
        };
        self.remove_entry(index);
        true
    }

    fn unspared(&self, held: &BTreeSet<u64>) -> Option<usize> {
        let spared = self.conversation_checkpoints();
        self.victim(|entry| !spared.contains(&entry.id) && !held.contains(&entry.id))
    }

    /// The entry worth least ([`Self::worth`]) without submitted uses that
    /// `eligible` admits; of equal worth, the least recently used.
    fn victim(&self, eligible: impl Fn(&CachedPrefix<S>) -> bool) -> Option<usize> {
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.submitted == 0 && eligible(entry))
            .map(|(index, entry)| (index, self.worth(index), entry.last_use))
            .min_by(|a, b| a.1.total_cmp(&b.1).then(a.2.cmp(&b.2)))
            .map(|(index, _, _)| index)
    }

    /// The prefill tokens entry `index` saves a request, in expectation:
    /// the tokens it holds beyond the deepest shorter entry on its path that
    /// a hit would fall back to (`entry.saved_tokens`), times its chance of
    /// a hit per lookup. The chance is Laplace's estimate from the lookups
    /// since it was retained, `(hits + 1) / (lookups + 2)`: an entry no
    /// lookup has seen yet is as likely hit as not, and each lookup that
    /// misses it lowers it.
    fn worth(&self, index: usize) -> f64 {
        let entry = &self.entries[index];
        let lookups = self.lookups - entry.lookups_at_retain;
        let chance = (entry.hits + 1) as f64 / (lookups + 2) as f64;
        entry.saved_tokens as f64 * chance
    }

    /// Compute the fallback entry ID and exact tokens `target` holds beyond
    /// the deepest other entry in `entries` a hit on its path would resume
    /// from instead: one retained under the same method, at least
    /// [`MIN_PREFIX_HIT`] deep, whose path is a prefix of its own.
    fn compute_fallback(entries: &[CachedPrefix<S>], target: &CachedPrefix<S>, min_hit: usize) -> (Option<u64>, usize) {
        let target_pos = target.position();
        let target_method = std::mem::discriminant(&target.method);
        let mut best_id = None;
        let mut best_pos = 0usize;
        for other in entries {
            let pos = other.position();
            if other.id == target.id
                || pos < min_hit
                || pos >= target_pos
                || pos <= best_pos
                || std::mem::discriminant(&other.method) != target_method
            {
                continue;
            }
            if other.key.is_prefix_of(&target.key) {
                best_id = Some(other.id);
                best_pos = pos;
            }
        }
        (best_id, target_pos - best_pos)
    }

    /// Push `entry` into `self.entries`, initializing its fallback and
    /// `saved_tokens` and tightening any deeper existing entries it becomes
    /// the new fallback for.
    fn push_entry(&mut self, mut entry: CachedPrefix<S>) {
        let min_hit = self.thresholds.min_prefix_hit;
        let (fallback_id, saved_tokens) = Self::compute_fallback(&self.entries, &entry, min_hit);
        entry.fallback_id = fallback_id;
        entry.saved_tokens = saved_tokens;
        let new_pos = entry.position();
        let new_id = entry.id;
        if new_pos >= min_hit {
            let new_method = std::mem::discriminant(&entry.method);
            for existing in &mut self.entries {
                let candidate = existing.position().saturating_sub(new_pos);
                if existing.position() > new_pos
                    && candidate < existing.saved_tokens
                    && std::mem::discriminant(&existing.method) == new_method
                    && entry.key.is_prefix_of(&existing.key)
                {
                    existing.saved_tokens = candidate;
                    existing.fallback_id = Some(new_id);
                }
            }
        }
        self.entries.push(entry);
        self.refresh_checkpoints();
    }

    /// Remove `self.entries[index]` and re-parent any remaining entry whose
    /// `fallback_id` was the removed entry directly to its equal-key sibling
    /// or its own fallback (zero prefix rescans because prefixes form a tree).
    fn remove_entry(&mut self, index: usize) {
        let min_hit = self.thresholds.min_prefix_hit;
        let removed = self.entries.remove(index);
        // When a deeper checkpoint is evicted, future lookups that would have
        // resumed from it fall back to `removed.fallback_id`: transfer recency
        // so the surviving parent never appears artificially stale (#632).
        if let Some(fb_id) = removed.fallback_id {
            if let Some(fb) = self.entries.iter_mut().find(|entry| entry.id == fb_id) {
                fb.lookups_at_retain = fb.lookups_at_retain.max(removed.lookups_at_retain);
                fb.last_use = fb.last_use.max(removed.last_use);
            }
        }
        let removed_pos = removed.position();
        if removed_pos >= min_hit {
            let removed_method = std::mem::discriminant(&removed.method);
            let removed_fallback_pos = removed_pos - removed.saved_tokens;
            let sibling = self
                .entries
                .iter()
                .find(|other| {
                    other.position() == removed_pos
                        && std::mem::discriminant(&other.method) == removed_method
                        && other.key == removed.key
                })
                .map(|other| other.id);
            for entry in &mut self.entries {
                if entry.fallback_id == Some(removed.id) {
                    if let Some(sibling_id) = sibling {
                        entry.fallback_id = Some(sibling_id);
                    } else {
                        entry.fallback_id = removed.fallback_id;
                        entry.saved_tokens = entry.position() - removed_fallback_pos;
                    }
                }
            }
        }
        self.refresh_checkpoints();
    }

    /// The checkpoints the plan charges the most recently cached
    /// conversation: its latest finished turn, which its next turn extends;
    /// its latest prompt boundary, which a repeat of the prompt resumes from;
    /// and the user-turn branch on the latest entry's path (falling back to
    /// the deepest regular branch when no user-turn branch is marked), so
    /// multi-step tool loops keep their pre-loop fallback checkpoint spared
    /// within the conversation checkpoint budget.
    fn conversation_checkpoints(&self) -> &[u64] {
        &self.checkpoints[..self.checkpoints_len]
    }

    fn refresh_checkpoints(&mut self) {
        let latest = |point: CachePoint| {
            self.entries
                .iter()
                .filter(|entry| !entry.tainted && entry.point == point)
                .max_by_key(|entry| entry.id)
        };
        let terminal = latest(CachePoint::Terminal);
        let boundary = latest(CachePoint::PromptBoundary);
        let path = self.entries.iter().filter(|entry| !entry.tainted).max_by_key(|entry| entry.id);
        let branch = path.and_then(|path| {
            self.entries
                .iter()
                .filter(|entry| {
                    !entry.tainted
                        && entry.point == CachePoint::UserBranch
                        && entry.key.is_prefix_of(&path.key)
                })
                .max_by_key(|entry| (entry.position(), entry.id))
                .or_else(|| {
                    self.entries
                        .iter()
                        .filter(|entry| {
                            !entry.tainted
                                && entry.point == CachePoint::Branch
                                && entry.key.is_prefix_of(&path.key)
                        })
                        .max_by_key(|entry| (entry.position(), entry.id))
                })
        });
        let mut len = 0;
        for entry in [terminal, boundary, branch].into_iter().flatten() {
            self.checkpoints[len] = entry.id;
            len += 1;
        }
        self.checkpoints_len = len;
    }

    /// Drop every entry without submitted uses.
    pub fn evict_all(&mut self) {
        let before = self.entries.len();
        self.entries.retain(|entry| entry.submitted != 0);
        if self.entries.len() != before {
            let min_hit = self.thresholds.min_prefix_hit;
            for i in 0..self.entries.len() {
                let (fallback_id, saved_tokens) =
                    Self::compute_fallback(&self.entries, &self.entries[i], min_hit);
                self.entries[i].fallback_id = fallback_id;
                self.entries[i].saved_tokens = saved_tokens;
            }
            self.refresh_checkpoints();
        }
    }

    fn evict_one_except(&mut self, keep: u64) -> bool {
        let Some(index) = self.victim(|entry| entry.id != keep) else {
            return false;
        };
        self.remove_entry(index);
        true
    }

    fn tick(&mut self) -> Result<u64, String> {
        self.clock = self
            .clock
            .checked_add(1)
            .ok_or("prefix cache LRU clock exhausted")?;
        Ok(self.clock)
    }
}
