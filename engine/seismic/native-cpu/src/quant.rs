//! The per-group activation rules: activations quantized for integer dot
//! products (below), and rows as NVFP4 operands ([`nvfp4`]).
//!
//! A row of activations is quantized once per call into blocks of
//! [`Q8_BLOCK`] values: eight [`Q8_GROUP`]-value (32-value) sub-blocks, each
//! with its own `f32` scale `d[g]` and codes `round(x / d[g])` in
//! `[-127, 127]`, and the sums of each 16 consecutive codes (which the
//! k-quant min terms use). A final partial block is padded with zero codes
//! and zero scales.
//!
//! Each sub-block's scale is `max|x| / 127` rounded to nearest; where that is
//! subnormal (`max|x| < 127 · 2^-126`) it is rounded up onto the subnormal grid
//! instead, so that every `|x / d| ≤ 127` and `d` is zero only when the
//! sub-block is. Each code is the stored scale's exact quotient rounded once,
//! half away from zero. A NaN or ±Inf value makes its sub-block's scale NaN
//! and every code in that sub-block 0, so the product is NaN. Every step is
//! scalar-exact, so every tier produces the same block, and CUDA's and
//! Metal's INT8 staging (over groups of 32, Metal's scale on F16's grid)
//! follow the same rule, which `tests/int8_rule` in `perchcore-kernels`
//! checks against this quantizer.
//!
//! Quantizing activations changes a projection's arithmetic: an entry offers
//! it as an `arithmetic` tuning parameter, validated like any other.

use crate::element::{f16_to_f32, f32_to_f16};
use seismic_lang::cpu::{CPU_Q8_ALIGNMENT, CPU_Q8_BYTES, CPU_Q8_GROUP, CPU_Q8_ROWS, CPU_Q8_VALUES};

pub mod nvfp4;

/// Values per quantized activation block (the k-quant super block).
pub const Q8_BLOCK: usize = CPU_Q8_VALUES as usize;

/// Values per quantized activation scale group (one packet).
pub const Q8_GROUP: usize = CPU_Q8_GROUP as usize;

/// Scale groups per quantized activation block.
pub const Q8_GROUPS: usize = Q8_BLOCK / Q8_GROUP;

/// Bytes of one quantized activation block, which declarations size their
/// scratch by as `Q8_BYTES`.
pub const Q8_BYTES: usize = CPU_Q8_BYTES as usize;

/// One block of quantized activations, the CPU INT8 form's
/// (`cpu::CPU_Q8_BYTES`): its codes first and the block aligned to
/// `cpu::CPU_Q8_ALIGNMENT`, so every packet's codes are whole vectors on
/// one cache line wherever the block lies.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct Q8Block {
    pub(crate) codes: [i8; Q8_BLOCK],
    /// Sums of codes `16 j .. 16 j + 16`.
    pub(crate) sums: [i16; Q8_BLOCK / 16],
    /// Scale of each 32-value sub-block (`32 g .. 32 g + 32`).
    pub(crate) d: [f32; Q8_GROUPS],
}

const _: () = assert!(
    std::mem::align_of::<Q8Block>() as u64 == CPU_Q8_ALIGNMENT
        && std::mem::size_of::<Q8Block>() as u64 == CPU_Q8_BYTES,
    "a Q8 block is the CPU INT8 form's"
);

const _: () = assert!(
    CPU_Q8_ALIGNMENT as usize == crate::isa::Tier::widest_vector(&crate::isa::Tier::EVERY),
    "the CPU INT8 form aligns its blocks to the widest vector of any tier"
);

impl Q8Block {
    pub const ZERO: Q8Block = Q8Block {
        codes: [0; Q8_BLOCK],
        sums: [0; Q8_BLOCK / 16],
        d: [0.0; Q8_GROUPS],
    };

    /// The block's codes.
    pub fn codes(&self) -> &[i8; Q8_BLOCK] {
        &self.codes
    }

    /// The block's per-sub-block scales (one per [`Q8_GROUP`] values).
    pub fn scales(&self) -> &[f32; Q8_GROUPS] {
        &self.d
    }

    /// Blocks as the one-row tiles they are: a block's codes, sums and
    /// scale are a one-row [`Q8Tile`]'s, byte for byte.
    pub fn as_tiles(blocks: &[Q8Block]) -> &[Q8Tile<1>] {
        const {
            assert!(
                std::mem::size_of::<Q8Block>() == std::mem::size_of::<Q8Tile<1>>()
                    && std::mem::align_of::<Q8Block>() == std::mem::align_of::<Q8Tile<1>>()
                    && std::mem::offset_of!(Q8Block, sums) == std::mem::offset_of!(Q8Tile<1>, sums)
                    && std::mem::offset_of!(Q8Block, d) == std::mem::offset_of!(Q8Tile<1>, d),
                "a block is a one-row tile"
            )
        };
        // SAFETY: the two are `repr(C)` of the same fields at the same
        // offsets (asserted), every bit pattern valid for both.
        unsafe { std::slice::from_raw_parts(blocks.as_ptr().cast(), blocks.len()) }
    }
}

/// Activation rows of one [`Q8Tile`]: the tile kernel's strip.
pub const TILE_ROWS: usize = CPU_Q8_ROWS as usize;

/// One block of `R` activation rows ([`TILE_ROWS`], or one: a
/// [`Q8Block`], `Q8Block::as_tiles`), interleaved for the tile kernel
/// (`weights::tile`): each row's codes, sums and scale exactly as its
/// [`Q8Block`], placed so that every ISA loads a strip's operands whole
/// (AVX2 broadcasts a row's four codes, AVX-512 its eight, NEON `ld2` yields
/// four rows' four codes a vector, SMMLA a row pair's eight; x86 broadcasts
/// a row's adjacent sums). Rows past an activation matrix's end are zero.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct Q8Tile<const R: usize = TILE_ROWS> {
    /// `codes[s][r]`: row `r`'s codes `8 s .. 8 s + 8`.
    pub(crate) codes: [[[i8; 8]; R]; Q8_BLOCK / 8],
    /// `sums[r]`: row `r`'s `Q8Block::sums`.
    pub(crate) sums: [[i16; Q8_BLOCK / 16]; R],
    /// `d[r]`: row `r`'s `Q8Block::d`.
    pub(crate) d: [[f32; Q8_GROUPS]; R],
}

const _: () = assert!(
    std::mem::size_of::<Q8Tile>() <= TILE_ROWS * Q8_BYTES && std::mem::align_of::<Q8Tile>() == CPU_Q8_ALIGNMENT as usize,
    "a tile fits its rows' blocks' bytes (`cpu::CPU_Q8_ROWS`)"
);

impl Q8Tile {
    pub const ZERO: Q8Tile = Q8Tile {
        codes: [[[0; 8]; TILE_ROWS]; Q8_BLOCK / 8],
        sums: [[0; Q8_BLOCK / 16]; TILE_ROWS],
        d: [[0.0; Q8_GROUPS]; TILE_ROWS],
    };

    /// Places `block` as row `row` of the tile at `tile`, writing that row's
    /// bytes alone: the tile's other rows may be written at the same time.
    ///
    /// # Safety
    /// `tile` is valid for writes, and nothing else writes row `row` of it.
    #[inline(always)]
    pub unsafe fn place(tile: *mut Q8Tile, row: usize, block: &Q8Block) {
        unsafe {
            for (step, codes) in block.codes.chunks_exact(8).enumerate() {
                std::ptr::addr_of_mut!((*tile).codes[step][row]).cast::<i8>().copy_from_nonoverlapping(codes.as_ptr(), 8);
            }
            std::ptr::addr_of_mut!((*tile).sums[row]).write(block.sums);
            std::ptr::addr_of_mut!((*tile).d[row]).write(block.d);
        }
    }

    /// Quantizes `values` (at most [`Q8_GROUP`] values, padded with zeros) into
    /// sub-block `group` (`0..Q8_GROUPS`) of row `row` of `tile`, writing only
    /// that sub-block's bytes of that row: other rows and other sub-blocks of
    /// the same row may be written at the same time.
    ///
    /// # Safety
    /// `tile` is valid for writes, `row < TILE_ROWS`, `group < Q8_GROUPS`, and
    /// nothing else writes sub-block `group` of row `row` of `tile`.
    #[inline(always)]
    pub unsafe fn quantize_group_into(tile: *mut Q8Tile, row: usize, group: usize, values: &[f32]) {
        let (codes, sums, d) = quantize_subblock(values);
        unsafe {
            for (s, chunk) in codes.chunks_exact(8).enumerate() {
                std::ptr::addr_of_mut!((*tile).codes[4 * group + s][row])
                    .cast::<i8>()
                    .copy_from_nonoverlapping(chunk.as_ptr(), 8);
            }
            std::ptr::addr_of_mut!((*tile).sums[row][2 * group]).write(sums[0]);
            std::ptr::addr_of_mut!((*tile).sums[row][2 * group + 1]).write(sums[1]);
            std::ptr::addr_of_mut!((*tile).d[row][group]).write(d);
        }
    }
}

impl Q8Block {
    /// Quantizes `values` (at most [`Q8_GROUP`] values, padded with zeros) into
    /// sub-block `group` (`0..Q8_GROUPS`) of `block`, writing only that
    /// sub-block's bytes: other sub-blocks of the same block may be written at
    /// the same time.
    ///
    /// # Safety
    /// `block` is valid for writes, `group < Q8_GROUPS`, and nothing else
    /// writes sub-block `group` of `block`.
    #[inline(always)]
    pub unsafe fn quantize_group_into(block: *mut Q8Block, group: usize, values: &[f32]) {
        let (codes, sums, d) = quantize_subblock(values);
        unsafe {
            std::ptr::addr_of_mut!((*block).codes[group * Q8_GROUP])
                .cast::<i8>()
                .copy_from_nonoverlapping(codes.as_ptr(), Q8_GROUP);
            std::ptr::addr_of_mut!((*block).sums[2 * group]).write(sums[0]);
            std::ptr::addr_of_mut!((*block).sums[2 * group + 1]).write(sums[1]);
            std::ptr::addr_of_mut!((*block).d[group]).write(d);
        }
    }
}

/// Quantizes `values` (at most [`Q8_GROUP`] values, padded with zeros) into one
/// sub-block's codes, half-sums, and scale, matching [`quantize`] bit for bit.
#[inline(always)]
fn quantize_subblock(values: &[f32]) -> ([i8; Q8_GROUP], [i16; 2], f32) {
    debug_assert!(values.len() <= Q8_GROUP);
    let mut codes = [0i8; Q8_GROUP];
    let d = if values.is_empty() {
        0.0
    } else {
        quantize_group::<F32Grid>(values, &mut codes[..values.len()])
    };
    let sums = [sum_16(&codes[..16]), sum_16(&codes[16..32])];
    (codes, sums, d)
}

/// Tiles of `m` activation rows of `blocks` blocks each: `[row group][block]`.
pub const fn tiles(m: usize, blocks: usize) -> usize {
    m.div_ceil(TILE_ROWS) * blocks
}

/// The `m` quantized rows `rows` (`blocks` blocks each, row after row) as
/// tiles (`[row group][block]`, [`tiles`] of them), rows past `m` zero.
pub fn interleave(rows: &[Q8Block], m: usize, blocks: usize, out: &mut [Q8Tile]) {
    assert!(rows.len() == m * blocks && out.len() == tiles(m, blocks), "{m} rows of {blocks} blocks");
    if blocks == 0 {
        return;
    }
    out.fill(Q8Tile::ZERO);
    for (row, blocks_of) in rows.chunks_exact(blocks).enumerate() {
        let group = &mut out[row / TILE_ROWS * blocks..][..blocks];
        for (tile, block) in group.iter_mut().zip(blocks_of) {
            // SAFETY: `tile` is this call's alone.
            unsafe { Q8Tile::place(tile, row % TILE_ROWS, block) };
        }
    }
}

/// Blocks needed for a row of `k` values.
pub const fn blocks(k: usize) -> usize {
    k.div_ceil(Q8_BLOCK)
}

/// Quantizes `x` into `out` (`blocks(x.len())` blocks).
#[inline(always)]
pub fn quantize(x: &[f32], out: &mut [Q8Block]) {
    let out = &mut out[..blocks(x.len())];
    for (values, block) in x.chunks(Q8_BLOCK).zip(out.iter_mut()) {
        for (g, d) in block.d.iter_mut().enumerate() {
            let start = g * Q8_GROUP;
            let codes = &mut block.codes[start..start + Q8_GROUP];
            if start < values.len() {
                let end = (start + Q8_GROUP).min(values.len());
                let group = &values[start..end];
                *d = quantize_group::<F32Grid>(group, &mut codes[..group.len()]);
                for code in &mut codes[group.len()..] {
                    *code = 0;
                }
            } else {
                *d = 0.0;
                codes.fill(0);
            }
        }
        for (j, sum) in block.sums.iter_mut().enumerate() {
            *sum = sum_16(&block.codes[16 * j..16 * j + 16]);
        }
    }
}

/// The format a block's scale is stored in, whose grid the rule rounds it
/// to: F32 for the CPU, F16 for Metal's INT8 form.
pub trait ScaleGrid {
    /// The least normal value of the grid.
    const LEAST_NORMAL: f32;
    /// `value` rounded to nearest on the grid.
    fn nearest(value: f32) -> f32;
    /// The grid value above `scale`, a subnormal or zero one.
    fn above(scale: f32) -> f32;
}

/// F32 scales.
pub struct F32Grid;

impl ScaleGrid for F32Grid {
    const LEAST_NORMAL: f32 = f32::MIN_POSITIVE;
    #[inline(always)]
    fn nearest(value: f32) -> f32 {
        value
    }
    #[inline(always)]
    fn above(scale: f32) -> f32 {
        f32::from_bits(scale.to_bits() + 1)
    }
}

/// F16 scales.
pub struct F16Grid;

impl ScaleGrid for F16Grid {
    const LEAST_NORMAL: f32 = f32::from_bits(0x3880_0000);
    #[inline(always)]
    fn nearest(value: f32) -> f32 {
        f16_to_f32(f32_to_f16(value))
    }
    #[inline(always)]
    fn above(scale: f32) -> f32 {
        f16_to_f32(f32_to_f16(scale) + 1)
    }
}

/// The scale of a group whose largest magnitude is `maximum`, on grid `G`:
/// `maximum / 127` rounded to nearest, or where that is subnormal, rounded
/// up onto the subnormal grid, so `maximum / d ≤ 127` and `d > 0` for every
/// nonzero `maximum`. A normal `d` rounded down leaves `maximum / d` within
/// one ulp of 127, which still rounds to 127.
#[inline(always)]
pub fn scale_on<G: ScaleGrid>(maximum: f32) -> f32 {
    let d = G::nearest(maximum / 127.0);
    // F64 holds `d · 127` exactly.
    if d < G::LEAST_NORMAL && f64::from(d) * 127.0 < f64::from(maximum) {
        G::above(d)
    } else {
        d
    }
}

/// The code of `value` under `scale`: the exact quotient (an F64 quotient of
/// two F32 values rounds like it) rounded once, half away from zero; 0 / 0
/// and a NaN scale code 0.
#[inline(always)]
pub fn code(value: f32, scale: f32) -> i8 {
    (f64::from(value) / f64::from(scale)).round() as i8
}

/// Quantizes a group on grid `G`: its scale, and its codes into `codes`
/// (`values.len()` of them). A NaN or ±Inf value makes the group's scale
/// NaN and every code 0, so the product is NaN. The codes are taken under
/// the scale of the group's [`largest`] magnitude as it is, NaN or +Inf for
/// such a group, under either of which every code is 0 (a finite value over
/// +Inf rounds to 0, and ±Inf over +Inf is NaN, which codes 0); only the
/// returned scale is then made NaN, off the codes' path.
#[inline(always)]
pub fn quantize_group<G: ScaleGrid>(values: &[f32], codes: &mut [i8]) -> f32 {
    let maximum = largest(values);
    let d = scale_on::<G>(maximum);
    #[cfg(target_arch = "aarch64")]
    neon::quantize_codes(values, d, codes);
    #[cfg(not(target_arch = "aarch64"))]
    for (code_out, value) in codes.iter_mut().zip(values) {
        *code_out = code(*value, d);
    }
    if maximum.is_finite() { d } else { f32::NAN }
}

/// Sum of 16 consecutive quantized codes.
#[inline(always)]
fn sum_16(codes: &[i8]) -> i16 {
    #[cfg(target_arch = "aarch64")]
    {
        neon::sum_16(codes)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        codes.iter().map(|code| i16::from(*code)).sum()
    }
}

/// The largest magnitude of `values`: NaN where any value is NaN, else
/// +Inf where any is ±Inf. The maximum is over the magnitudes' bits, whose
/// integer order is the magnitudes' with every NaN above +Inf, so a NaN
/// wins for the instructions of a float maximum (an AND and an integer
/// maximum in place of an absolute value and a float maximum).
#[inline(always)]
pub fn largest(values: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    let bits = neon::magnitudes(values);
    #[cfg(not(target_arch = "aarch64"))]
    let bits = magnitudes(values);
    f32::from_bits(bits)
}

/// The bits of an F32's magnitude.
const PERCHCORE: u32 = 0x7fff_ffff;

/// The integer maximum of the magnitudes' bits of `values` (0 for none).
#[inline(always)]
fn magnitudes(values: &[f32]) -> u32 {
    values.iter().fold(0, |maximum, value| maximum.max(value.to_bits() & PERCHCORE))
}

/// NEON quantization helpers: 4-wide magnitude reduction, 2-wide `f64`
/// division and tie-away rounding with exact parity to [`code`], and
/// 16-byte code sums.
#[cfg(target_arch = "aarch64")]
mod neon {
    use super::PERCHCORE;
    use std::arch::aarch64::*;

    #[inline(always)]
    pub(super) fn magnitudes(values: &[f32]) -> u32 {
        let pairs = values.chunks_exact(8);
        let rem = pairs.remainder().chunks_exact(4);
        // SAFETY: each load reads one whole chunk of four.
        unsafe {
            let magnitude = vdupq_n_u32(PERCHCORE);
            let mut max0 = vdupq_n_u32(super::magnitudes(rem.remainder()));
            let mut max1 = vdupq_n_u32(0);
            for pair in pairs {
                let p = pair.as_ptr().cast::<u32>();
                max0 = vmaxq_u32(max0, vandq_u32(vld1q_u32(p), magnitude));
                max1 = vmaxq_u32(max1, vandq_u32(vld1q_u32(p.add(4)), magnitude));
            }
            for vector in rem {
                max0 = vmaxq_u32(max0, vandq_u32(vld1q_u32(vector.as_ptr().cast()), magnitude));
            }
            vmaxvq_u32(vmaxq_u32(max0, max1))
        }
    }

    #[inline(always)]
    pub(super) fn quantize_codes(values: &[f32], scale: f32, codes: &mut [i8]) {
        let len = values.len().min(codes.len());
        let (values, codes) = (&values[..len], &mut codes[..len]);
        let mut v_chunks = values.chunks_exact(16);
        let mut c_chunks = codes.chunks_exact_mut(16);
        // SAFETY: each chunk holds 16 elements of `f32` / `i8`.
        unsafe {
            let scale = vdupq_n_f64(f64::from(scale));
            for (vs, cs) in v_chunks.by_ref().zip(c_chunks.by_ref()) {
                let p = vs.as_ptr();
                let v0 = vld1q_f32(p);
                let v1 = vld1q_f32(p.add(4));
                let v2 = vld1q_f32(p.add(8));
                let v3 = vld1q_f32(p.add(12));

                let q0 = vcvtaq_s64_f64(vdivq_f64(vcvt_f64_f32(vget_low_f32(v0)), scale));
                let q1 = vcvtaq_s64_f64(vdivq_f64(vcvt_high_f64_f32(v0), scale));
                let q2 = vcvtaq_s64_f64(vdivq_f64(vcvt_f64_f32(vget_low_f32(v1)), scale));
                let q3 = vcvtaq_s64_f64(vdivq_f64(vcvt_high_f64_f32(v1), scale));

                let q4 = vcvtaq_s64_f64(vdivq_f64(vcvt_f64_f32(vget_low_f32(v2)), scale));
                let q5 = vcvtaq_s64_f64(vdivq_f64(vcvt_high_f64_f32(v2), scale));
                let q6 = vcvtaq_s64_f64(vdivq_f64(vcvt_f64_f32(vget_low_f32(v3)), scale));
                let q7 = vcvtaq_s64_f64(vdivq_f64(vcvt_high_f64_f32(v3), scale));

                let s0 = vqmovn_high_s64(vqmovn_s64(q0), q1);
                let s1 = vqmovn_high_s64(vqmovn_s64(q2), q3);
                let s2 = vqmovn_high_s64(vqmovn_s64(q4), q5);
                let s3 = vqmovn_high_s64(vqmovn_s64(q6), q7);

                let h0 = vqmovn_high_s32(vqmovn_s32(s0), s1);
                let h1 = vqmovn_high_s32(vqmovn_s32(s2), s3);

                let b = vqmovn_high_s16(vqmovn_s16(h0), h1);
                vst1q_s8(cs.as_mut_ptr(), b);
            }
        }
        for (code_out, value) in c_chunks.into_remainder().iter_mut().zip(v_chunks.remainder()) {
            *code_out = super::code(*value, scale);
        }
    }

    #[inline(always)]
    pub(super) fn sum_16(codes: &[i8]) -> i16 {
        debug_assert_eq!(codes.len(), 16);
        // SAFETY: `codes` has 16 elements.
        unsafe { vaddlvq_s8(vld1q_s8(codes.as_ptr())) }
    }
}

/// Partition `0..total` across `parts` work items on [`TILE_ROWS`] (8-row)
/// panel boundaries whenever `parts <= ceil_div(total, TILE_ROWS)`, clamping
/// the final end to `total` so every item stays aligned with `rows8` panels;
/// falls back to scalar partitioning for finer grids (`parts > ceil_div(total, TILE_ROWS)`).
#[inline(always)]
pub fn panel_part_rows(part: u64, parts: u64, total: usize) -> std::ops::Range<usize> {
    let split = |p: u64, n: usize| (p as usize * n) / parts as usize;
    let panels = total.div_ceil(TILE_ROWS);
    if (parts as usize) > panels {
        return split(part, total)..split(part + 1, total);
    }
    let start = (split(part, panels) * TILE_ROWS).min(total);
    let end = (split(part + 1, panels) * TILE_ROWS).min(total);
    start..end
}
