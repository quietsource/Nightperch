//! Block sub-allocation shared by the backends that own their device memory
//! (CUDA, Vulkan). Device memory is taken from the driver in blocks, and an
//! allocation is a range of a block, so a model's many small tensors cost
//! no per-allocation driver rounding. Blocks grow from 64 MiB to the cap; a
//! request of more than half the first block gets a block of its own. A
//! block is charged whole to its backend's own ledger entry
//! ([`charge_block`]), and each range is carved from it for the entry the
//! allocation names, so a block's free space is the backend's own bytes.

use crate::errors::ExecutionError;
use seismic_memory::entry::{Change, Charge, Entry, Wiring};
use std::sync::Arc;

pub const FIRST_BLOCK_BYTES: u64 = 64 << 20;
/// Maximum size of a per-owner shared block (`64 MiB → 128 MiB`).
///
/// Allocations above `FIRST_BLOCK_BYTES / 2` (`32 MiB`, [`takes_own_block`])
/// already take their own dedicated block, so only `<= 32 MiB` tensors share
/// blocks. Because blocks are strictly per-owner (`belongs_to(entry)`), any
/// uncarved tail left in an owner's final shared block after static weight
/// loading is permanently stranded on the device's own entry (`compute_bytes`).
/// Capping shared blocks at `128 MiB` keeps a `4:1` ratio above `32 MiB`
/// (low internal fragmentation and low driver allocation count well below
/// Vulkan's `4096` `maxMemoryAllocationCount`) while bounding worst-case
/// per-owner final-block stranding to `< 128 MiB` instead of `512 MiB–1 GiB`.
pub const SHARED_BLOCK_CAP_BYTES: u64 = 128 << 20;
pub const BLOCK_CAP_BYTES: u64 = 1 << 30;

/// The free ranges `(offset, bytes)` of one block, sorted and coalesced.
#[derive(Debug)]
pub struct FreeRanges {
    bytes: u64,
    free: Vec<(u64, u64)>,
}

impl FreeRanges {
    pub fn new(bytes: u64) -> Self {
        Self {
            bytes,
            free: vec![(0, bytes)],
        }
    }

    /// The offset of a range of `bytes` aligned to `alignment`, first fit.
    pub fn take(&mut self, bytes: u64, alignment: u64) -> Option<u64> {
        let (index, start) = self
            .free
            .iter()
            .enumerate()
            .find_map(|(index, (offset, size))| {
                let start = offset.next_multiple_of(alignment);
                (start + bytes <= offset + size).then_some((index, start))
            })?;
        let (offset, size) = self.free.remove(index);
        if start + bytes < offset + size {
            self.free
                .insert(index, (start + bytes, offset + size - start - bytes));
        }
        if start > offset {
            self.free.insert(index, (offset, start - offset));
        }
        Some(start)
    }

    /// Return a range; true when the block is entirely free afterwards.
    pub fn give(&mut self, offset: u64, bytes: u64) -> bool {
        let free = &mut self.free;
        let index = free.partition_point(|(start, _)| *start < offset);
        free.insert(index, (offset, bytes));
        if index + 1 < free.len() && free[index].0 + free[index].1 == free[index + 1].0 {
            free[index].1 += free.remove(index + 1).1;
        }
        if index > 0 && free[index - 1].0 + free[index - 1].1 == free[index].0 {
            free[index - 1].1 += free.remove(index).1;
        }
        free.len() == 1 && free[0] == (0, self.bytes)
    }

    /// Unallocated bytes of the block.
    pub fn free_bytes(&self) -> u64 {
        self.free.iter().map(|(_, bytes)| bytes).sum()
    }
}

/// A block as the packing rule sees it: its size, whether it is an
/// allocation's own (`takes_own_block`), and its free ranges. The backends'
/// blocks and a replay's (`Packing`) are placed by the same rule.
pub trait PackedBlock {
    fn bytes(&self) -> u64;
    fn own(&self) -> bool;
    /// The offset of a range taken from the block's free ranges, first fit.
    fn take(&self, bytes: u64, alignment: u64) -> Option<u64>;
}

impl<B: PackedBlock> PackedBlock for std::sync::Arc<B> {
    fn bytes(&self) -> u64 {
        (**self).bytes()
    }
    fn own(&self) -> bool {
        (**self).own()
    }
    fn take(&self, bytes: u64, alignment: u64) -> Option<u64> {
        (**self).take(bytes, alignment)
    }
}

/// Where an allocation goes among `blocks` matching `eligible`, in order:
/// the first shared block with a free range that fits it, and the range's offset.
pub fn first_fit_where<B: PackedBlock>(
    blocks: &[B],
    bytes: u64,
    alignment: u64,
    mut eligible: impl FnMut(&B) -> bool,
) -> Option<(usize, u64)> {
    blocks
        .iter()
        .enumerate()
        .filter(|(_, block)| !block.own() && eligible(block))
        .find_map(|(index, block)| block.take(bytes, alignment).map(|offset| (index, offset)))
}

/// Where an allocation goes among `blocks`, in order: the first shared block
/// with a free range that fits it, and the range's offset.
pub fn first_fit<B: PackedBlock>(blocks: &[B], bytes: u64, alignment: u64) -> Option<(usize, u64)> {
    first_fit_where(blocks, bytes, alignment, |_| true)
}

/// The largest shared block matching `eligible`, the one a new shared block doubles.
pub fn largest_shared_where<B: PackedBlock>(
    blocks: &[B],
    mut eligible: impl FnMut(&B) -> bool,
) -> Option<u64> {
    blocks
        .iter()
        .filter(|block| !block.own() && eligible(block))
        .map(PackedBlock::bytes)
        .max()
}

/// The largest shared block, the one a new shared block doubles.
pub fn largest_shared<B: PackedBlock>(blocks: &[B]) -> Option<u64> {
    largest_shared_where(blocks, |_| true)
}

/// A replay of the packing rule over a sequence of allocations, holding
/// only the blocks' sizes and free ranges: the device memory a backend's
/// blocks hold for those allocations, and what of it no allocation uses,
/// without a device. Every new shared block is the doubled one, as where
/// the backend's own entry admits it: the most free space the sequence
/// leaves.
pub struct Packing {
    cap: u64,
    granularity: u64,
    minimum_alignment: u64,
    /// Optional remaining spare budget on `own` (`None` = roomy, nominal
    /// `block_bytes`; `Some(spare)` = pressure-limited, applying the exact
    /// same halving rule as `charge_block_for`). Signed so mandatory
    /// granularity slack exceeding available spare is retained as debt across
    /// later carves rather than saturated to 0 and wrongly credited back.
    spare_budget: Option<i128>,
    /// Optional remaining unallocated claim bytes per owner, mirroring runtime
    /// `Entry::remaining_claim_bytes()` to cap new shared blocks before halving.
    owner_remaining: std::collections::BTreeMap<usize, u64>,
    blocks: Vec<ReplayedBlock>,
}

struct ReplayedBlock {
    owner: usize,
    bytes: u64,
    own: bool,
    free: std::cell::RefCell<FreeRanges>,
}

impl PackedBlock for ReplayedBlock {
    fn bytes(&self) -> u64 {
        self.bytes
    }
    fn own(&self) -> bool {
        self.own
    }
    fn take(&self, bytes: u64, alignment: u64) -> Option<u64> {
        self.free.borrow_mut().take(bytes, alignment)
    }
}

impl Packing {
    /// The blocks of a backend whose blocks are at most `cap`, in whole
    /// `granularity` units, with ranges at least `minimum_alignment` aligned.
    pub fn new(cap: u64, granularity: u64, minimum_alignment: u64) -> Self {
        Self {
            cap,
            granularity,
            minimum_alignment,
            spare_budget: None,
            owner_remaining: std::collections::BTreeMap::new(),
            blocks: Vec::new(),
        }
    }

    /// Constrain new shared blocks to `spare` bytes of uncarved slack on the
    /// store's own entry, applying the exact same halving rule as
    /// [`charge_block_for`].
    pub fn with_spare_budget(mut self, spare: u64) -> Self {
        self.spare_budget = Some(i128::from(spare));
        self
    }

    /// Supply each owner's total pre-claimed bytes so new shared blocks are
    /// capped against remaining claim bytes before halving, matching runtime
    /// `Entry::remaining_claim_bytes()` in [`charge_block_for`].
    pub fn with_owner_claims(mut self, claims: impl IntoIterator<Item = (usize, u64)>) -> Self {
        self.owner_remaining = claims.into_iter().collect();
        self
    }

    /// Place an allocation of `bytes` aligned to `alignment`, as the
    /// backend's blocks would, under owner `0`.
    pub fn allocate(&mut self, bytes: u64, alignment: u64) -> Result<(), ExecutionError> {
        self.allocate_for_owner(0, bytes, alignment)
    }

    /// Place an allocation of `bytes` aligned to `alignment` for ledger-entry
    /// `owner`, matching the exact runtime placement, claim-bounding, and
    /// halving rules of CUDA and Vulkan (`first_fit_where`,
    /// `largest_shared_where`, `Entry::remaining_claim_bytes`, and
    /// [`charge_block_for`] halving when [`Self::with_spare_budget`] is set).
    pub fn allocate_for_owner(
        &mut self,
        owner: usize,
        bytes: u64,
        alignment: u64,
    ) -> Result<(), ExecutionError> {
        let bytes = bytes.max(1);
        let alignment = alignment.max(self.minimum_alignment);
        let remaining_after = self.owner_remaining.get_mut(&owner).map(|rem| {
            *rem = rem.saturating_sub(bytes);
            *rem
        });
        if let Some((_, _)) =
            first_fit_where(&self.blocks, bytes, alignment, |block| block.owner == owner)
        {
            if let Some(spare) = &mut self.spare_budget {
                *spare += i128::from(bytes);
            }
            return Ok(());
        }
        let own = takes_own_block(bytes, self.cap);
        let needed = bytes
            .checked_next_multiple_of(self.granularity)
            .ok_or_else(|| {
                ExecutionError::AllocationFailed(format!(
                    "block allocation of {bytes} bytes overflows granularity {}",
                    self.granularity
                ))
            })?;
        let mut nominal = block_bytes(
            largest_shared_where(&self.blocks, |block| block.owner == owner),
            self.cap,
            bytes,
            self.granularity,
        );
        if let Some(remaining) = remaining_after {
            let entry_cap = bytes
                .saturating_add(remaining)
                .checked_next_multiple_of(self.granularity)
                .unwrap_or(u64::MAX);
            nominal = nominal.min(entry_cap).max(needed);
        }
        let size = match &mut self.spare_budget {
            Some(spare) => {
                let mut candidate = nominal;
                while i128::from(candidate - bytes) > *spare && candidate > needed {
                    candidate = halve_block_candidate(candidate, needed, self.granularity);
                }
                *spare -= i128::from(candidate - bytes);
                candidate
            }
            None => nominal,
        };
        let mut free = FreeRanges::new(size);
        free.take(bytes, alignment)
            .expect("a new block holds its first allocation");
        self.blocks.push(ReplayedBlock {
            owner,
            bytes: size,
            own,
            free: std::cell::RefCell::new(free),
        });
        Ok(())
    }

    /// The device memory the blocks hold.
    pub fn held_bytes(&self) -> u64 {
        self.blocks.iter().map(|block| block.bytes).sum()
    }

    /// What of the blocks no allocation uses.
    pub fn free_bytes(&self) -> u64 {
        self.blocks
            .iter()
            .map(|block| block.free.borrow().free_bytes())
            .sum()
    }

    /// Unavoidable stranded bytes under the active placement regime: every
    /// uncarved free byte remaining across all per-owner blocks (`own`,
    /// pressure-clamped, and unclamped shared blocks alike). Because CUDA and
    /// Vulkan blocks are strictly per-owner (`belongs_to(entry)`), no other
    /// ledger entry can carve from an owner's shared blocks after that owner
    /// finishes allocating, so every remaining free byte stays charged on
    /// `self.own` (`CommittedKind::Device`).
    pub fn stranded_bytes(&self) -> u64 {
        self.free_bytes()
    }
}

/// One halving step toward `needed` in whole `granularity` multiples, shared
/// by [`charge_block_for`], [`Packing::allocate_for_owner`], and backend
/// driver-OOM block step-down.
pub fn halve_block_candidate(candidate: u64, needed: u64, granularity: u64) -> u64 {
    let halved = (candidate / 2).next_multiple_of(granularity).max(needed);
    if halved < candidate { halved } else { needed }
}

/// Whether an allocation of `bytes` takes a block of its own, which nothing
/// else shares and no later block doubles: one of more than half the first
/// block (or of the cap). Sharing doubled blocks, a run of such allocations
/// (a model's expert stacks) would hold a tail of each block that fits none
/// of them and that the model's few smaller tensors never fill: 343 MiB
/// stacks two to a 1 GiB block held 5.0 GB free beside Nemotron 3.5
/// Lightning's 20.5 GB, and 450 MiB stacks 5.4 GB beside Qwen3.8 Flash
/// Next's 73.5 GB, against a one-block allowance.
pub fn takes_own_block(bytes: u64, cap: u64) -> bool {
    bytes > FIRST_BLOCK_BYTES.min(cap) / 2
}

/// The size of a new block for an allocation of `bytes`: double the largest
/// shared block (64 MiB first) up to `min(cap, SHARED_BLOCK_CAP_BYTES)`, in
/// whole `granularity` units, so many smaller allocations cost one driver
/// allocation without stranding hundreds of MiB in an owner's final shared
/// block. An allocation that takes its own block (`takes_own_block`) gets its
/// own size rounded up to the granularity.
pub fn block_bytes(largest: Option<u64>, cap: u64, bytes: u64, granularity: u64) -> u64 {
    let needed = bytes.next_multiple_of(granularity);
    let shared_cap = cap.min(SHARED_BLOCK_CAP_BYTES);
    let doubled = largest
        .map_or(FIRST_BLOCK_BYTES, |largest| largest * 2)
        .min(shared_cap);
    if takes_own_block(bytes, cap) || needed > doubled / 2 {
        needed
    } else {
        doubled
    }
}

/// The charge of a new block for an allocation of `bytes`, taken on `own`
/// (the backend's own entry, which a block's free space is) before the
/// driver allocates it, in the `change` its caller holds open
/// ([`Entry::change`]) until the block is allocated and backed by the
/// charge ([`seismic_memory::entry::Backed::allocate`]): the block [`block_bytes`] sizes where `own` admits
/// it, else only the allocation's whole granules, which leave the block no
/// free space; refused when `own` admits not even those. The block's size
/// is the charge's bytes. Blocks are a discrete device's memory (CUDA's,
/// Vulkan's), which the host OS never wires: pageable.
pub fn charge_block(
    change: &Change,
    own: &Arc<dyn Entry>,
    largest: Option<u64>,
    cap: u64,
    bytes: u64,
    granularity: u64,
) -> Result<Charge, ExecutionError> {
    let size = block_bytes(largest, cap, bytes, granularity);
    let needed = bytes.next_multiple_of(granularity);
    if size > needed {
        Charge::take_unclaimed(change, own, size, Wiring::Pageable)
            .or_else(|_| Charge::take(change, own, needed, Wiring::Pageable))
            .map_err(ExecutionError::from)
    } else {
        Charge::take(change, own, needed, Wiring::Pageable).map_err(ExecutionError::from)
    }
}

/// Like [`charge_block`], but charges the first allocation's `bytes` directly
/// to `entry` (drawing on its already-committed claim) and only the uncarved
/// block remainder `size - bytes` to `own`. Returns `(remainder, first)`.
pub fn charge_block_for(
    change: &Change,
    own: &Arc<dyn Entry>,
    entry: &Arc<dyn Entry>,
    largest: Option<u64>,
    cap: u64,
    bytes: u64,
    granularity: u64,
) -> Result<(Charge, Charge), ExecutionError> {
    let first = Charge::take(change, entry, bytes, Wiring::Pageable).map_err(ExecutionError::from)?;
    let needed = bytes.next_multiple_of(granularity);
    let mut size = block_bytes(largest, cap, bytes, granularity);
    if let Some(remaining) = entry.remaining_claim_bytes() {
        let entry_cap = bytes
            .saturating_add(remaining)
            .checked_next_multiple_of(granularity)
            .unwrap_or(u64::MAX);
        size = size.min(entry_cap).max(needed);
    }
    let take_slack = |total: u64| {
        let slack = total - bytes;
        if slack == 0 {
            Ok(Charge::took(change, own, 0, Wiring::Pageable))
        } else {
            Charge::take_unclaimed(change, own, slack, Wiring::Pageable)
        }
    };
    let mut candidate = size;
    let remainder = loop {
        match take_slack(candidate) {
            Ok(charge) => break charge,
            Err(_) if candidate > needed => {
                // Step down by half (whole granules) so a tight store still
                // opens a shared block that fits its room instead of falling
                // straight to per-tensor dedicated granules.
                candidate = halve_block_candidate(candidate, needed, granularity);
            }
            Err(_) => {
                // Mandatory driver granularity rounding (`needed - bytes < granularity`)
                // for an already-admitted `first` allocation is block slack: record it
                // on `own` rather than refusing the admitted allocation.
                break Charge::took(change, own, needed - bytes, Wiring::Pageable);
            }
        }
    };
    Ok((remainder, first))
}
