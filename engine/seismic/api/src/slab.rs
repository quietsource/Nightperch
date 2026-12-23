//! Slab stores: logical tensors over fixed-size slabs, each slab one
//! granule of a store's pool ([`crate::Pool`]), bound through an address
//! table that device work reads as it runs.

use crate::{Charges, Element, Pool, Tensor, TensorError};
pub use seismic_runtime::pool::SlabFill;
use seismic_runtime::pool::{SlabGeometry, SlabStore};

/// One component region repeated for every row in a slab. `row_shape`
/// excludes the leading row axis.
#[derive(Clone, Debug)]
pub struct SlabRegion {
    pub element: Element,
    pub row_shape: Vec<u64>,
}

/// Device-independent physical layout of a slab store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlabLayout {
    pub slab_bytes: u64,
    pub address_table_bytes: u64,
    /// The least multiple of every region's alignment in a slab: a slab
    /// whose storage starts at a multiple of it in its allocation lays its
    /// regions out aligned as one of its own allocation does.
    pub slab_alignment: u64,
}

impl SlabLayout {
    pub fn for_regions(
        rows_per_slab: u64,
        logical_rows: u64,
        regions: &[SlabRegion],
    ) -> Result<Self, TensorError> {
        let (bytes, _, capacity, slab_alignment) =
            layout_regions(rows_per_slab, logical_rows, regions)?;
        let region_count = u64::try_from(regions.len())
            .map_err(|_| TensorError::SlabLayout("region count exceeds u64".into()))?;
        let (address_table_bytes, _) =
            Tensor::canonical_layout(Element::u32(), &[region_count, capacity as u64, 2])?;
        Ok(Self {
            slab_bytes: bytes,
            address_table_bytes,
            slab_alignment,
        })
    }
}

/// A slab's bytes, each region's offset in it, the slots of the logical
/// rows, and the alignment every offset is a multiple of.
fn layout_regions(
    rows_per_slab: u64,
    logical_rows: u64,
    regions: &[SlabRegion],
) -> Result<(u64, Vec<u64>, usize, u64), TensorError> {
    if rows_per_slab == 0 || logical_rows == 0 || regions.is_empty() {
        return Err(TensorError::SlabLayout(
            "a slab needs rows, logical extent and at least one region".into(),
        ));
    }
    let capacity = usize::try_from(logical_rows.div_ceil(rows_per_slab))
        .map_err(|_| TensorError::SlabLayout("slab capacity exceeds host domain".into()))?;
    let mut offsets = Vec::with_capacity(regions.len());
    let mut bytes = 0u64;
    let mut slab_alignment = 1u64;
    for region in regions {
        if region.row_shape.contains(&0) {
            return Err(TensorError::SlabLayout(
                "region row dimensions must be positive".into(),
            ));
        }
        let extents = std::iter::once(rows_per_slab)
            .chain(region.row_shape.iter().copied())
            .collect::<Vec<_>>();
        let (length, alignment) = Tensor::canonical_layout(region.element, &extents)?;
        let alignment = alignment.max(seismic_runtime::pool::BLOCK_ALIGNMENT);
        // The least multiple of every region's alignment.
        let (mut a, mut b) = (slab_alignment, alignment);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        slab_alignment = slab_alignment / a * alignment;
        bytes = bytes
            .checked_add(alignment - 1)
            .map(|value| value / alignment * alignment)
            .ok_or_else(|| TensorError::SlabLayout("slab offset overflows".into()))?;
        offsets.push(bytes);
        bytes = bytes
            .checked_add(length)
            .ok_or_else(|| TensorError::SlabLayout("slab size overflows".into()))?;
    }
    Ok((bytes, offsets, capacity, slab_alignment))
}

/// Slabs of fixed size backing a common logical row domain, each one granule
/// of a pool, claimed and released in process. Indices are stable while
/// backed, and the lowest free index is backed first. Each region's logical
/// tensor binds the region's address table, which stays valid as slabs are
/// added, freed and moved; a free slot names a zero slab of the pool, so a
/// masked load of it reads device memory of a whole slab.
pub struct SlabTensor {
    pool: Pool,
    store: SlabStore,
}

impl SlabTensor {
    /// A store of `regions`, `rows_per_slab` rows a slab over
    /// `logical_rows`, its slabs granules of `pool`, every slot free. Refused
    /// where a slab exceeds the pool's granule. Its address table is
    /// allocated through `charges`.
    pub fn in_pool(
        charges: &Charges,
        pool: &Pool,
        rows_per_slab: u64,
        logical_rows: u64,
        regions: &[SlabRegion],
    ) -> Result<Self, TensorError> {
        Self::in_pool_over(charges, pool, rows_per_slab, logical_rows, regions, Vec::new())
    }

    /// [`Self::in_pool`] whose leading slots are lent: `leading` holds one
    /// tensor per region, each `[lent * rows_per_slab, ...row_shape]` of its
    /// region's element, a contiguous canonical view of storage the caller
    /// made on the pool's device. Slots `0..lent` view those rows for the
    /// store's life and are never freed ([`Self::free_slab`] refuses them);
    /// device work bound to the store orders against that storage too.
    pub fn in_pool_over(
        charges: &Charges,
        pool: &Pool,
        rows_per_slab: u64,
        logical_rows: u64,
        regions: &[SlabRegion],
        leading: Vec<Tensor>,
    ) -> Result<Self, TensorError> {
        let (slab_bytes, offsets, capacity, slab_alignment) =
            layout_regions(rows_per_slab, logical_rows, regions)?;
        let geometry = SlabGeometry {
            rows_per_slab,
            logical_rows,
            capacity,
            slab_bytes,
            slab_alignment,
            regions: regions
                .iter()
                .zip(&offsets)
                .map(|(region, &offset)| (region.element.id(), region.row_shape.clone(), offset))
                .collect(),
        };
        let lent = leading.iter().map(|tensor| tensor.inner().clone()).collect::<Vec<_>>();
        let store = SlabStore::in_pool(charges.inner(), pool.inner(), geometry, &lent)?;
        Ok(Self { pool: pool.clone(), store })
    }

    /// The pool the store's slabs are granules of.
    pub fn pool(&self) -> &Pool {
        &self.pool
    }

    pub fn rows_per_slab(&self) -> u64 {
        self.store.geometry().rows_per_slab
    }

    pub fn logical_rows(&self) -> u64 {
        self.store.geometry().logical_rows
    }

    /// The bytes of one slab, its regions laid out within it.
    pub fn slab_bytes(&self) -> u64 {
        self.store.geometry().slab_bytes
    }

    pub fn capacity(&self) -> usize {
        self.store.geometry().capacity
    }

    pub fn region_count(&self) -> usize {
        self.store.geometry().regions.len()
    }

    pub fn region_offset(&self, index: usize) -> Option<u64> {
        self.store.geometry().regions.get(index).map(|(_, _, offset)| *offset)
    }

    /// The device bytes the store holds of its own: its address table. Its
    /// slabs are its pool's granules ([`Pool::held_bytes`]), its lent slabs
    /// their owner's.
    pub fn address_table_bytes(&self) -> u64 {
        self.capacity() as u64 * self.region_count() as u64 * 8
    }

    /// The leading slots whose slabs are lent ([`Self::in_pool_over`]).
    pub fn lent(&self) -> usize {
        self.store.lent()
    }

    /// The backed slots, in order.
    pub fn backed(&self) -> Vec<usize> {
        self.store.backed()
    }

    /// The number of backed slots, without allocating.
    pub fn backed_count(&self) -> usize {
        self.store.backed_count()
    }

    /// Whether slot `index` is backed by a slab, without creating a view.
    pub fn is_backed(&self, index: usize) -> bool {
        self.store.is_backed(index)
    }

    /// Back the lowest free slot with a granule of the pool, growing the
    /// pool by a block, admitted by its entry, where none is free: the slot.
    /// Refused where every slot is backed, or with the entry's capacity
    /// error where it refuses the block. Never waits on device work.
    pub fn add_slab(&self, fill: SlabFill) -> Result<usize, TensorError> {
        self.store.add_slab(fill)
    }

    /// Like [`Self::add_slab`], skipping slots below `start_slot`.
    pub fn add_slab_from(&self, start_slot: usize, fill: SlabFill) -> Result<usize, TensorError> {
        self.store.add_slab_from(start_slot, fill)
    }

    /// Back the `count` lowest free slots with granules of the pool in one
    /// batch, growing the pool by blocks, admitted by its entry, where none
    /// are free: the slots in ascending order. Refused where fewer than
    /// `count` slots are free, or with the entry's capacity error where it
    /// refuses a block (on refusal, no slot is backed). Never waits on device
    /// work.
    pub fn add_slabs(&self, count: usize, fill: SlabFill) -> Result<Vec<usize>, TensorError> {
        self.store.add_slabs(count, fill)
    }

    /// Like [`Self::add_slabs`], skipping slots below `start_slot`.
    pub fn add_slabs_from(&self, start_slot: usize, count: usize, fill: SlabFill) -> Result<Vec<usize>, TensorError> {
        self.store.add_slabs_from(start_slot, count, fill)
    }

    /// Back `count` slots starting at `start_slot` by aliasing contiguous slices
    /// of `backing` (stride `slot_stride_bytes >= slab_bytes`) outside the pool's
    /// granule tracker, for flight-serialized scratch shared across groups.
    pub fn alias_buffer_from(
        &self,
        start_slot: usize,
        count: usize,
        backing: &Tensor,
        slot_stride_bytes: u64,
    ) -> Result<Vec<usize>, TensorError> {
        self.store
            .alias_buffer_from(start_slot, count, backing.inner(), slot_stride_bytes)
    }

    /// Count of device-ordered table repoints (`moves::submit`) submitted for
    /// this store so far.
    pub fn device_repoints(&self) -> u64 {
        self.store.device_repoints()
    }

    /// Permute backed slots according to `moves` (`(from_slot, to_slot)` pairs)
    /// while no device work or external views hold those slots. Pure `>= lent`
    /// chains/cycles execute as O(1) zero-copy pointer-table swaps; cycles
    /// touching `0..lent` execute hazard-free wave copies across all backends.
    pub fn permute_slots(
        &self,
        moves: &[(usize, usize)],
        scratch_slot: Option<usize>,
        charges: &Charges,
    ) -> Result<(), TensorError> {
        self.store.permute_slots(moves, scratch_slot, charges.inner())
    }

    /// Preemptible variant of [`Self::permute_slots`]: polls `stop` between
    /// bounded copy waves and returns the exact `(from_slot, to_slot)` moves
    /// physically completed on the device.
    pub fn permute_slots_until(
        &self,
        moves: &[(usize, usize)],
        scratch_slot: Option<usize>,
        charges: &Charges,
        stop: &std::sync::atomic::AtomicBool,
    ) -> Result<Vec<(usize, usize)>, TensorError> {
        self.store
            .permute_slots_until(moves, scratch_slot, charges.inner(), stop)
    }

    /// Free slot `index`: its table entries name the pool's zero slab from
    /// now, and its granule returns to the pool once no view of it remains
    /// and the device work submitted by then completes, so work in flight
    /// reads it whole. Never waits on device work. False for a free slot;
    /// refused for a lent one.
    pub fn free_slab(&self, index: usize) -> Result<bool, TensorError> {
        self.store.free_slab(index)
    }

    /// Free every backed slot in `indices` in one batched table repoint: each
    /// slot's entries name the pool's zero slab and its granule returns to the
    /// pool once no view of it remains and the device work submitted by then
    /// completes. Never fails due to transient device/driver refusal (defers
    /// absent-table repoint until the next repoint or compute submission while
    /// releasing the granules immediately). Refused (`SlabLayout`) if any
    /// index is a lent slot.
    pub fn free_slabs(&self, indices: &[usize]) -> Result<usize, TensorError> {
        self.store.free_slabs(indices)
    }

    /// Region `region`'s address table: `[capacity, 2]` u32, entry `i` the
    /// 64-bit device address of slot `i`'s rows of the region. A record port
    /// binds a one-row-a-slab region's records through it.
    pub fn address_table(&self, region: usize) -> Result<Tensor, TensorError> {
        self.store.table(region).map(Tensor::of_inner)
    }

    /// Region `region` of slot `index`'s slab, `[rows_per_slab,
    /// ...row_shape]`; none for a free slot. It holds the slab's bytes while
    /// it lives, freed or not.
    pub fn slab_region(&self, index: usize, region: usize) -> Result<Option<Tensor>, TensorError> {
        Ok(self.store.slab_region(index, region)?.map(Tensor::of_inner))
    }

    /// A view of rows `start..start + rows` of region `region`, which lie in
    /// one backed slab.
    pub fn region_rows(&self, region: usize, start: u64, rows: u64) -> Result<Tensor, TensorError> {
        let rows_per_slab = self.rows_per_slab();
        let end = start
            .checked_add(rows)
            .ok_or_else(|| TensorError::SlabLayout("span end overflows".into()))?;
        if rows == 0 || end > self.logical_rows() || (end - 1) / rows_per_slab != start / rows_per_slab {
            return Err(TensorError::SlabLayout("span must lie within one slab".into()));
        }
        let index = usize::try_from(start / rows_per_slab)
            .map_err(|_| TensorError::SlabLayout("slab index exceeds host domain".into()))?;
        let slab = self
            .slab_region(index, region)?
            .ok_or_else(|| TensorError::SlabLayout("span refers to a free slab".into()))?;
        let local = start % rows_per_slab;
        slab.slice_leading(local, local + rows)
    }

    /// The logical tensor of region `region`, `[logical_rows,
    /// ...row_shape]`. Its native binding is the region's address table,
    /// which device work reads as it runs: it stays valid as slabs are
    /// added, freed and moved.
    pub fn logical_region(&self, region: usize) -> Result<Tensor, TensorError> {
        self.store.logical_region(region).map(Tensor::of_inner)
    }

    /// Attach an unsettled `AdoptFence` to backed `slot` so downstream tests
    /// can deterministically exercise the window between `Slots::adopt` and
    /// copy settlement on any backend.
    #[cfg(feature = "fixtures")]
    pub fn attach_pending_adopt_for_test(&self, slot: usize) -> seismic_runtime::pool::PendingAdoptGate {
        self.store.attach_pending_adopt_for_test(slot)
    }
}
