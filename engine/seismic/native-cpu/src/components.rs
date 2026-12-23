//! Component instances: the element-specific inner loops, compiled once
//! for the program per tier × component × row block, and resolved into
//! typed handles when a kernel is prepared.
//!
//! The components are the registry's: build.rs instantiates one per decode
//! of the weight elements (`COMPONENT_OF`), which elements of one decode in
//! different layouts share. Each instance is a `#[target_feature]` function
//! of its tier wrapping a generic body of `weights`; the body inlines into it
//! and compiles with the tier's features. A call covers a whole row block
//! across the reduction dimension, so the one indirect call per block is
//! amortized.

use crate::isa::Tier;
use crate::quant::{Q8Block, Q8Tile};
use crate::weights::{
    self, Placement, codes, scales, Carried, Delta, DenseRows, Direct, E4m3, FloatRows, Format, Grid, Hier,
    Minimum, NoDelta, PackedRows, Planes, RowGeometry, Scales, SignedBias, Unbiased,
};
use seismic_lang::ids::RepresentationId;

include!(concat!(env!("OUT_DIR"), "/elements.rs"));

/// Row blocks of the dot component, in the order of [`WeightKernels::dot`]:
/// up to the largest row group a layout's rows share their bytes in
/// (`weights::Placement::row_block`).
pub const ROW_BLOCKS: [usize; 5] = [1, 2, 4, 8, 16];

/// Activation rows of one quantized dot component call, in the order of
/// [`WeightKernels::dot_q8`]'s instances: what `Format::dot_q8` decodes a
/// weight block once for.
const ACTIVATION_GROUPS: [usize; 3] = [1, 2, 4];

type DecodeFn = unsafe fn(*const u8, &RowGeometry, usize, *mut f32);
type DecodeBPanelI8_256Fn = unsafe fn(*const u8, &RowGeometry, usize, usize, *mut [u32; 16], *mut [f32; 16]);
type DotFn = unsafe fn(*const u8, &RowGeometry, *const f32, usize, *mut f32);
type DotQ8Fn = unsafe fn(*const u8, &RowGeometry, *const Q8Block, usize, *mut f32);
type DotQ8TilesFn = unsafe fn(*const u8, &RowGeometry, *const Q8Block, usize, *mut f32, usize) -> bool;
type TileFn = unsafe fn(*const u8, &RowGeometry, usize, *const Q8Tile, usize, usize, *mut f32);
type SpanFn = unsafe fn(*const u8, &RowGeometry, usize, *const Q8Block, usize, usize, *mut f32);

/// The instances of one component on one tier.
#[derive(Clone, Copy)]
pub struct WeightKernels {
    pub tier: Tier,
    decode: DecodeFn,
    decode_b_panel_i8_256: DecodeBPanelI8_256Fn,
    /// One instance per entry of [`ROW_BLOCKS`].
    dot: [DotFn; 5],
    /// The same against quantized activation rows, one instance per entry
    /// of [`ROW_BLOCKS`] by entry of [`ACTIVATION_GROUPS`].
    dot_q8: [[DotQ8Fn; 3]; 5],
    /// Whole 16-row tiles against quantized activations, where the element
    /// has a whole-tile form (`Format::dot_q8_tiles`).
    dot_q8_tiles: DotQ8TilesFn,
    /// Rows against several quantized activation rows, where the element
    /// has the tile form (`Format::tile_q8`, `tiled`).
    tile_q8: Option<TileFn>,
    /// Any number of `rows8` rows against any number of quantized activation
    /// rows in one call (`weights::dot_q8_tile`), where the element has the
    /// tile form: the loop over row blocks is inside the call, not around
    /// it.
    dot_q8_span: Option<SpanFn>,
}

impl std::fmt::Debug for WeightKernels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WeightKernels")
            .field("tier", &self.tier)
            .finish()
    }
}

/// The index of `block` in [`ROW_BLOCKS`].
fn row_block(block: usize) -> usize {
    ROW_BLOCKS
        .iter()
        .position(|known| *known == block)
        .unwrap_or_else(|| panic!("a dot row block has {block} rows; blocks are {ROW_BLOCKS:?}"))
}

impl WeightKernels {
    /// Decodes the `k` values of the row at `row` into `out`.
    ///
    /// # Safety
    /// `row` addresses a row of this component's elements with `geometry`.
    #[inline(always)]
    pub unsafe fn decode(&self, row: *const u8, geometry: &RowGeometry, k: usize, out: &mut [f32]) {
        assert!(out.len() >= k);
        unsafe { (self.decode)(row, geometry, k, out.as_mut_ptr()) }
    }

    /// Decodes `cols` (`<= 16`) rows from `first` directly into an AMX-INT8 B-panel
    /// (`b_panel`: `[k.div_ceil(64) * 16][16]` dwords) and per-256-value-group `f32` scales.
    ///
    /// # Safety
    /// `first` addresses `cols` rows of this component's elements with `geometry`.
    #[inline(always)]
    pub unsafe fn decode_b_panel_i8_256(
        &self,
        first: *const u8,
        geometry: &RowGeometry,
        cols: usize,
        k: usize,
        b_panel: &mut [[u32; 16]],
        b_scales: &mut [[f32; 16]],
    ) {
        assert!(cols <= 16);
        assert!(b_panel.len() >= k.div_ceil(64) * 16);
        assert!(b_scales.len() >= k.div_ceil(256));
        unsafe {
            (self.decode_b_panel_i8_256)(
                first,
                geometry,
                cols,
                k,
                b_panel.as_mut_ptr(),
                b_scales.as_mut_ptr(),
            )
        }
    }

    /// `out[r] = row r · x` for the `out.len()` rows from `rows` (an entry
    /// of [`ROW_BLOCKS`]), `geometry.stride` bytes apart.
    ///
    /// # Safety
    /// `rows` addresses that many rows with `geometry` and `x.len()` values.
    #[inline(always)]
    pub unsafe fn dot(&self, rows: *const u8, geometry: &RowGeometry, x: &[f32], out: &mut [f32]) {
        let block = row_block(out.len());
        unsafe { (self.dot[block])(rows, geometry, x.as_ptr(), x.len(), out.as_mut_ptr()) }
    }

    /// As [`WeightKernels::dot`] of a block of `R = out.len() / m` rows,
    /// against each of the `m` activation rows of `k` values quantized into
    /// `x` (`quant::blocks(k)` blocks each, row after row), activation-major:
    /// `out[a R + r] = row r · activation a`. Where it [`Self::spans`], `R`
    /// is any row count and the activation rows go in one call; the others
    /// go in the largest groups that fit ([`ACTIVATION_GROUPS`]), each one pass over
    /// the weight rows decoding every block once for the group
    /// (`weights::dot_q8_rows`); every activation row's sums are the ones it
    /// has alone.
    ///
    /// # Safety
    /// `rows` addresses that many rows with `geometry` and `k` values.
    #[inline(always)]
    pub unsafe fn dot_q8(
        &self,
        rows: *const u8,
        geometry: &RowGeometry,
        x: &[Q8Block],
        k: usize,
        out: &mut [f32],
    ) {
        let blocks = crate::quant::blocks(k);
        let activations = x.len() / blocks;
        assert!(
            activations > 0 && x.len() == activations * blocks && out.len() % activations == 0,
            "{} quantized activation blocks of {k}-value rows for {} sums",
            x.len(),
            out.len()
        );
        let width = out.len() / activations;
        if let Some(span) = self.span(geometry, activations) {
            return unsafe { span(rows, geometry, width, x.as_ptr(), activations, k, out.as_mut_ptr()) };
        }
        let block = row_block(width);
        let mut done = 0;
        while done < activations {
            let group = ACTIVATION_GROUPS
                .iter()
                .rposition(|group| *group <= activations - done)
                .expect("the one-row group fits any remainder");
            let (x, out) = (x[done * blocks..].as_ptr(), out[done * width..].as_mut_ptr());
            unsafe { (self.dot_q8[block][group])(rows, geometry, x, k, out) };
            done += ACTIVATION_GROUPS[group];
        }
    }

    /// `out.len()` rows from `rows` (a multiple of 16, each 16 a tile)
    /// against quantized activations `x`, where the element has a
    /// whole-tile form for them (`Format::dot_q8_tiles`): the sums
    /// [`Self::dot_q8`] gives, bit for bit. False, `out` untouched, where it
    /// has none.
    ///
    /// # Safety
    /// `rows` addresses `out.len()` rows with `geometry` and `k` values.
    pub unsafe fn dot_q8_tiles(&self, rows: *const u8, geometry: &RowGeometry, x: &[Q8Block], k: usize, out: &mut [f32]) -> bool {
        assert_eq!(x.len(), crate::quant::blocks(k), "quantized activation blocks of a {k}-value row");
        unsafe { (self.dot_q8_tiles)(rows, geometry, x.as_ptr(), k, out.as_mut_ptr(), out.len()) }
    }

    /// The call that takes any number of rows and activation rows at once
    /// ([`Self::dot_q8`]'s whole span), for `activations` rows against
    /// `rows8` rows of an element with the tile form, where it is the
    /// cheaper: always for codes in panels, which its tiles read where they
    /// lie; for grid entries, which both forms decode alike, only for more
    /// activation rows than a row call takes, since a row call feeds each
    /// decoded packet to its dots directly where the tile form transposes
    /// it into a panel first.
    fn span(&self, geometry: &RowGeometry, activations: usize) -> Option<SpanFn> {
        let pays = !geometry.grids || activations > ACTIVATION_GROUPS[ACTIVATION_GROUPS.len() - 1];
        self.dot_q8_span.filter(|_| geometry.placement == Placement::Rows8 && pays)
    }

    /// Whether [`Self::dot_q8`] takes any row count in one call, not row
    /// blocks ([`ROW_BLOCKS`]) a call, for every count of activation rows.
    pub fn spans(&self, geometry: &RowGeometry) -> bool {
        self.span(geometry, 1).is_some()
    }

    /// Whether the element has the tile form ([`Self::tile_q8`]).
    pub fn tiled(&self) -> bool {
        self.tile_q8.is_some()
    }

    /// `out[a n + r] = row r · activation a` for the `n` rows from `rows`
    /// and the `m` activation rows of `x` (`quant::tiles(m, blocks(k))`
    /// tiles), `out.len() = m n`: each weight block decoded once for all
    /// `m`, every output the sums [`Self::dot_q8`] gives its row alone, bit
    /// for bit.
    ///
    /// # Safety
    /// `rows` addresses `n` rows with `geometry` and `k` values; the element
    /// is [`Self::tiled`].
    #[inline(always)]
    pub unsafe fn tile_q8(&self, rows: *const u8, geometry: &RowGeometry, n: usize, x: &[Q8Tile], m: usize, k: usize, out: &mut [f32]) {
        let tile = self.tile_q8.expect("an element with the tile form");
        assert!(
            x.len() == crate::quant::tiles(m, crate::quant::blocks(k)) && out.len() == m * n,
            "{} tiles of {m} activation rows of {k} values for {} products of {n} rows",
            x.len(),
            out.len()
        );
        unsafe { tile(rows, geometry, n, x.as_ptr(), m, k, out.as_mut_ptr()) }
    }
}

/// `[kernels::<C>(), ..]` of the listed components, in the tier module that
/// expands it.
macro_rules! kernel_table {
    ($($component:ty),* $(,)?) => {
        [$(kernels::<$component>()),*]
    };
}

/// Each tier's component instances, in a module named for the tier, one per
/// tier of `seismic_cpu_tiers::tiers!` of this architecture, `TABLES`, every
/// tier's table, and (in tests) `inlined_of`, every tier's inlined dots.
macro_rules! tier_components {
    ($($tier:ident $module:ident $arch:tt [$($feature:tt),*];)*) => {
    $(
        #[cfg(target_arch = $arch)]
        pub(crate) mod $module {
            use super::*;

            #[target_feature($(enable = $feature),*)]
            unsafe fn decode<W: Format>(
                row: *const u8,
                geometry: &RowGeometry,
                k: usize,
                out: *mut f32,
            ) {
                let out = unsafe { std::slice::from_raw_parts_mut(out, k) };
                unsafe { weights::decode_row::<W, crate::isa::$tier>(row, geometry, k, out) }
            }

            #[target_feature($(enable = $feature),*)]
            unsafe fn decode_b_panel_i8_256<W: Format>(
                first: *const u8,
                geometry: &RowGeometry,
                cols: usize,
                k: usize,
                b_panel: *mut [u32; 16],
                b_scales: *mut [f32; 16],
            ) {
                let b_panel = unsafe { std::slice::from_raw_parts_mut(b_panel, k.div_ceil(64) * 16) };
                let b_scales = unsafe { std::slice::from_raw_parts_mut(b_scales, k.div_ceil(256)) };
                unsafe {
                    W::decode_b_panel_i8_256::<crate::isa::$tier>(
                        first,
                        geometry,
                        cols,
                        k,
                        b_panel,
                        b_scales,
                    )
                }
            }

            #[target_feature($(enable = $feature),*)]
            unsafe fn dot<W: Format, const R: usize>(
                rows: *const u8,
                geometry: &RowGeometry,
                x: *const f32,
                k: usize,
                out: *mut f32,
            ) {
                let x = unsafe { std::slice::from_raw_parts(x, k) };
                let result =
                    unsafe { weights::dot_rows::<W, R, crate::isa::$tier>(rows, geometry, x, k) };
                unsafe { std::ptr::copy_nonoverlapping(result.as_ptr(), out, R) };
            }

            #[target_feature($(enable = $feature),*)]
            unsafe fn dot_q8<W: Format, const R: usize, const M: usize>(
                rows: *const u8,
                geometry: &RowGeometry,
                x: *const Q8Block,
                k: usize,
                out: *mut f32,
            ) {
                let x = unsafe { std::slice::from_raw_parts(x, M * crate::quant::blocks(k)) };
                let result = unsafe {
                    weights::dot_q8_rows::<W, R, M, crate::isa::$tier>(rows, geometry, x, k)
                };
                unsafe { std::ptr::copy_nonoverlapping(result.as_ptr().cast::<f32>(), out, M * R) };
            }

            /// The tile form of the quantized dot of `n` `rows8` rows against
            /// `m` activation rows: one instance a format, called once for
            /// all the rows of a span, not once a row block.
            #[target_feature($(enable = $feature),*)]
            unsafe fn dot_q8_span<W: Format>(
                rows: *const u8,
                geometry: &RowGeometry,
                n: usize,
                x: *const Q8Block,
                m: usize,
                k: usize,
                out: *mut f32,
            ) {
                let x = unsafe { std::slice::from_raw_parts(x, m * crate::quant::blocks(k)) };
                let out = unsafe { std::slice::from_raw_parts_mut(out, m * n) };
                unsafe { weights::dot_q8_tile::<W, crate::isa::$tier>(rows, geometry, n, x, m, k, out) }
            }

            #[target_feature($(enable = $feature),*)]
            unsafe fn dot_q8_tiles<W: Format>(
                rows: *const u8,
                geometry: &RowGeometry,
                x: *const Q8Block,
                k: usize,
                out: *mut f32,
                len: usize,
            ) -> bool {
                let x = unsafe { std::slice::from_raw_parts(x, crate::quant::blocks(k)) };
                let out = unsafe { std::slice::from_raw_parts_mut(out, len) };
                unsafe { W::dot_q8_tiles::<crate::isa::$tier>(rows, geometry, x, k, out) }
            }

            #[target_feature($(enable = $feature),*)]
            unsafe fn tile_q8<W: Format>(
                rows: *const u8,
                geometry: &RowGeometry,
                n: usize,
                x: *const Q8Tile,
                m: usize,
                k: usize,
                out: *mut f32,
            ) {
                let x = unsafe { std::slice::from_raw_parts(x, crate::quant::tiles(m, crate::quant::blocks(k))) };
                let out = unsafe { std::slice::from_raw_parts_mut(out, m * n) };
                unsafe { W::tile_q8::<crate::isa::$tier, { crate::quant::TILE_ROWS }>(rows, geometry, n, x, m, k, out) }
            }

            const fn kernels<W: Format>() -> WeightKernels {
                WeightKernels {
                    tier: Tier::$tier,
                    decode: decode::<W>,
                    decode_b_panel_i8_256: decode_b_panel_i8_256::<W>,
                    dot: [dot::<W, 1>, dot::<W, 2>, dot::<W, 4>, dot::<W, 8>, dot::<W, 16>],
                    dot_q8: [
                        [dot_q8::<W, 1, 1>, dot_q8::<W, 1, 2>, dot_q8::<W, 1, 4>],
                        [dot_q8::<W, 2, 1>, dot_q8::<W, 2, 2>, dot_q8::<W, 2, 4>],
                        [dot_q8::<W, 4, 1>, dot_q8::<W, 4, 2>, dot_q8::<W, 4, 4>],
                        [dot_q8::<W, 8, 1>, dot_q8::<W, 8, 2>, dot_q8::<W, 8, 4>],
                        [dot_q8::<W, 16, 1>, dot_q8::<W, 16, 2>, dot_q8::<W, 16, 4>],
                    ],
                    dot_q8_tiles: dot_q8_tiles::<W>,
                    tile_q8: if W::TILED { Some(tile_q8::<W> as TileFn) } else { None },
                    dot_q8_span: if W::TILED { Some(dot_q8_span::<W> as SpanFn) } else { None },
                }
            }

            pub(crate) static KERNELS: [WeightKernels; COMPONENTS] = with_components!(kernel_table);
        }
    )*

        /// Every tier's component table of this architecture, in
        /// `Tier::all` order.
        static TABLES: &[&[WeightKernels; COMPONENTS]] =
            &[$(#[cfg(target_arch = $arch)] &$module::KERNELS),*];

    };
}

seismic_cpu_tiers::tiers!(tier_components);

/// The component index of element `element`, or `None` when it has none.
fn component(element: RepresentationId) -> Option<usize> {
    COMPONENT_OF[element.position()]
}

/// The components of storage element `element` (`registry::storage_of`) on
/// `tier`, or `None` when it has none.
pub(crate) fn resolve(tier: Tier, element: RepresentationId) -> Option<&'static WeightKernels> {
    let component = component(element)?;
    TABLES
        .iter()
        .map(|table| &table[component])
        .find(|kernels| kernels.tier == tier)
}
