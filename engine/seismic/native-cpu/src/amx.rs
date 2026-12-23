//! BF16 tiled projection microkernel for Intel AMX-BF16 (`tdpbf16ps`) and
//! AMD Zen 4 / Intel AVX-512 BF16 (`vdpbf16ps`).
//!
//! Activation rows are pre-packed once during the projection's `form` launch
//! into contiguous `16 x 32` BF16 A-tiles (`pack_a_row`). Each work item
//! decodes its weight rows (`n <= 128`) once into VNNI-packed BF16 B-tiles and
//! accumulates `BF16 x BF16 -> F32` across the full `K` dimension using either:
//! - Intel AMX-BF16 (`tdpbf16ps`): hazard-free 2x2 tile blocking (`tmm0..tmm3`
//!   C, `tmm4..tmm5` A, `tmm6..tmm7` B), or
//! - AVX-512 BF16 (`vdpbf16ps`): 16-accumulator ZMM register blocking
//!   (`8 x 32` for 2 B-panels, `16 x 16` for 1 B-panel) over the exact same
//!   A-tile and B-panel layout.

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
use std::cell::RefCell;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
use std::sync::OnceLock;

use crate::Weights;

/// Activation rows per pre-packed BF16 A-tile.
pub const A_TILE_ROWS: usize = 16;

/// K elements per BF16 tile step (32 BF16 values = 64 bytes per tile row).
pub const A_TILE_K: usize = 32;

/// K elements per INT8 AMX tile step (64 INT8 values = 64 bytes per tile row).
pub const A_TILE_I8_K: usize = 64;

/// Bytes per `16 x 32` BF16 (or `16 x 64` INT8) AMX A-tile.
pub const A_TILE_BYTES: usize = A_TILE_ROWS * A_TILE_K * 2;

/// Maximum output columns per single (`tile_bf16_stream`) or paired
/// (`tile_pair_bf16_stream`) work item (8 single / 16 paired B-panels).
pub const MAX_TILE_N: usize = 128;

/// Maximum B-panels held simultaneously in thread-local scratch (`16 * 16 = 256` cols).
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
const MAX_PANELS: usize = 16;

/// K-tiles per L2-resident K-blocking strip (`80 * 32 = 2560` K elements =
/// `80 KB` per B-panel, keeping up to 8 paired panels = `640 KB` + active A
/// strip + `64 KB` C tiles strictly inside 2 MB L2 with zero C-tile reloads
/// for `K <= 2560`).
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
const K_TILES_BLK: usize = 80;

/// Maximum M-tiles (`32 * 16 = 512` rows) accumulated across the outer K-strip
/// loop so `b_panels` stays hot across long M passes while `c_tiles` stays
/// compact (`<= 256 KB` for 8 panels) in L2.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
const M_BLK_TILES: usize = 32;

/// Total bytes of pre-packed BF16 A-tiles for `m` activation rows of width `k`.
/// Panics on overflow in both debug and release builds.
#[inline(always)]
pub const fn a_tiles_bytes(m: usize, k: usize) -> usize {
    let m_tiles = m.div_ceil(A_TILE_ROWS);
    let k_tiles = k.div_ceil(A_TILE_K);
    let Some(tiles) = m_tiles.checked_mul(k_tiles) else {
        panic!("a_tiles_bytes tile count overflow");
    };
    let Some(bytes) = tiles.checked_mul(A_TILE_BYTES) else {
        panic!("a_tiles_bytes byte count overflow");
    };
    bytes
}

/// Checked `(panel_bytes, total_bytes)` for `n.div_ceil(16)` VNNI BF16 B-panels
/// of `panel_k_tiles` K-tiles each, shared by packers and prepacked consumers.
/// Panics on overflow in both debug and release builds.
#[inline(always)]
fn checked_b_panels_extents(name: &str, n: usize, panel_k_tiles: usize) -> (usize, usize) {
    let num_panels = n.div_ceil(16);
    let panel_bytes = panel_k_tiles
        .checked_mul(A_TILE_BYTES)
        .unwrap_or_else(|| panic!("{name} panel_bytes overflow"));
    let total_bytes = num_panels
        .checked_mul(panel_bytes)
        .unwrap_or_else(|| panic!("{name} total_bytes overflow"));
    (panel_bytes, total_bytes)
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bf16Engine {
    None,
    Avx512Bf16,
    AmxBf16,
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[inline(always)]
fn engine() -> Bf16Engine {
    static ENGINE: OnceLock<Bf16Engine> = OnceLock::new();
    *ENGINE.get_or_init(detect_engine)
}

/// Whether the host supports a BF16 tiled projection engine (Intel AMX-BF16
/// with OS `XFEATURE_XTILEDATA` permission, or AVX-512 BF16 `vdpbf16ps`).
#[inline(always)]
pub fn available() -> bool {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        engine() != Bf16Engine::None
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        false
    }
}

/// Whether the host supports hardware Intel AMX-BF16 (`tdpbf16ps`) with OS
/// `XFEATURE_XTILEDATA` permission (excludes AVX-512 BF16 fallback).
#[inline(always)]
pub fn amx_bf16_available() -> bool {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        engine() == Bf16Engine::AmxBf16
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        false
    }
}

/// Whether the host supports Intel AMX-INT8 (`tdpbssd`) with OS
/// `XFEATURE_XTILEDATA` permission and AVX-512F+BW.
#[inline(always)]
pub fn int8_available() -> bool {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        static HAS_AMX_INT8: OnceLock<bool> = OnceLock::new();
        *HAS_AMX_INT8.get_or_init(|| {
            if engine() != Bf16Engine::AmxBf16 {
                return false;
            }
            if !(std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw"))
            {
                return false;
            }
            // CPUID leaf 7 subleaf 0 EDX bit 25 = AMX-INT8.
            let leaf7 = unsafe { std::arch::x86_64::__cpuid_count(7, 0) };
            (leaf7.edx & (1 << 25)) != 0
        })
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        false
    }
}

/// Whether `(m, k)` should use the AMX-INT8 tiled projection path:
/// requires AMX-INT8 hardware, `m >= 64`, `k >= 256` (guaranteeing `A_i8` +
/// per-row metadata fit inside `a_tiles_bytes(m, k)`), and `m >= ceil(k / 32)`
/// (guaranteeing `projection::parts(k, m) == 1` so every row is packed whole).
#[inline(always)]
pub fn use_int8(m: usize, k: usize) -> bool {
    int8_available() && m >= 64 && k >= 64 && m >= crate::quant::blocks(k)
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn detect_engine() -> Bf16Engine {
    if !seismic_lang::cpu::host_bf16_tiles() {
        return Bf16Engine::None;
    }
    // Check CPUID leaf 7 subleaf 0 EDX: bit 24 = AMX-TILE, bit 22 = AMX-BF16.
    // SAFETY: CPUID is always available on x86_64.
    let cpuid0 = unsafe { std::arch::x86_64::__cpuid(0) };
    if cpuid0.eax >= 7 {
        let leaf7 = unsafe { std::arch::x86_64::__cpuid_count(7, 0) };
        let has_amx_tile = (leaf7.edx & (1 << 24)) != 0;
        let has_amx_bf16 = (leaf7.edx & (1 << 22)) != 0;
        if has_amx_tile && has_amx_bf16 {
            // Linux x86_64 SYS_arch_prctl = 158, ARCH_REQ_XCOMP_PERM = 0x1023,
            // XFEATURE_XTILEDATA = 18.
            const SYS_ARCH_PRCTL: i64 = 158;
            const ARCH_REQ_XCOMP_PERM: usize = 0x1023;
            const XFEATURE_XTILEDATA: usize = 18;
            let ret: i64;
            // SAFETY: standard Linux syscall requesting AMX tile state permission.
            unsafe {
                std::arch::asm!(
                    "syscall",
                    inlateout("rax") SYS_ARCH_PRCTL => ret,
                    in("rdi") ARCH_REQ_XCOMP_PERM,
                    in("rsi") XFEATURE_XTILEDATA,
                    out("rcx") _,
                    out("r11") _,
                    options(nostack),
                );
            }
            if ret == 0 {
                return Bf16Engine::AmxBf16;
            }
        }
    }
    Bf16Engine::Avx512Bf16
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[repr(C, align(64))]
struct TileCfg {
    palette_id: u8,
    start_row: u8,
    reserved_0: [u8; 14],
    colsb: [u16; 16],
    rows: [u8; 16],
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct AlignedF32<const N: usize>([f32; N]);

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct BTileRow([u32; 16]);

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
struct AmxScratch {
    w_f32: Vec<f32>,
    /// Contiguous BF16 weight rows for up to 16 columns of one B-panel
    /// (`16 * k_tiles * 16` u32 BF16 pairs), transposed in-register via
    /// AVX-512 16x16 u32 transpose directly into `b_panels[panel_idx]`.
    w_bf16_rows: Vec<u32>,
    /// Up to 16 VNNI-packed B-panel groups (`[16][k_tiles * 16]` 64-byte rows = 256 cols).
    b_panels: [Vec<BTileRow>; MAX_PANELS],
    /// L2-resident F32 accumulator tiles (`<= M_BLK_TILES * MAX_PANELS`) for
    /// K-outer multi-panel AMX execution (`run_amx_bf16_panels`).
    c_tiles: Vec<AlignedF32<256>>,
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
impl AmxScratch {
    fn new() -> Self {
        Self {
            w_f32: Vec::new(),
            w_bf16_rows: Vec::new(),
            b_panels: std::array::from_fn(|_| Vec::new()),
            c_tiles: Vec::new(),
        }
    }

    fn prepare_panel(
        &mut self,
        panel_idx: usize,
        weights: &Weights<'_>,
        first: usize,
        cols: usize,
        k: usize,
        k_tiles: usize,
        k_pad: usize,
    ) {
        debug_assert!(cols <= 16);
        let pairs_len = k_tiles * 16;
        if self.w_f32.len() < k {
            self.w_f32.resize(k, 0.0);
        }
        let rows_len = 16 * pairs_len;
        if self.w_bf16_rows.len() < rows_len {
            self.w_bf16_rows.resize(rows_len, 0);
        }
        let panel = &mut self.b_panels[panel_idx];
        if panel.len() < pairs_len {
            panel.resize(pairs_len, BTileRow([0u32; 16]));
        }
        for r in 0..cols {
            weights.decode_row(first + r, &mut self.w_f32[..k]);
            let dst_u16 = self.w_bf16_rows[r * pairs_len..(r + 1) * pairs_len].as_mut_ptr().cast::<u16>();
            // SAFETY: `available()` was verified by the entrypoint; `dst_u16` has `k_pad` u16s.
            unsafe {
                f32_to_bf16_padded(self.w_f32.as_ptr(), dst_u16, k, k_pad);
            }
        }
        if cols < 16 {
            self.w_bf16_rows[cols * pairs_len..rows_len].fill(0);
        }
        // SAFETY: `available()` implies AVX-512F; `w_bf16_rows` holds 16 rows
        // of `pairs_len` u32s and `panel` holds `k_tiles * 16` BTileRows.
        unsafe {
            transpose_b_panel_avx512(self.w_bf16_rows.as_ptr(), panel.as_mut_ptr(), k_tiles, pairs_len);
        }
    }

    /// Packs two paired weight blocks (`n <= 8` rows each) into a single
    /// 16-column B-panel (`panel_idx = 0`) using the vectorized 16x16 transpose.
    fn prepare_paired_single_panel(
        &mut self,
        first: &Weights<'_>,
        first_from: usize,
        second: &Weights<'_>,
        second_from: usize,
        n: usize,
        k: usize,
        k_tiles: usize,
        k_pad: usize,
    ) {
        debug_assert!(n <= 8);
        let pairs_len = k_tiles * 16;
        if self.w_f32.len() < k {
            self.w_f32.resize(k, 0.0);
        }
        let rows_len = 16 * pairs_len;
        if self.w_bf16_rows.len() < rows_len {
            self.w_bf16_rows.resize(rows_len, 0);
        }
        let panel = &mut self.b_panels[0];
        if panel.len() < pairs_len {
            panel.resize(pairs_len, BTileRow([0u32; 16]));
        }
        for r in 0..n {
            first.decode_row(first_from + r, &mut self.w_f32[..k]);
            let dst_u16 = self.w_bf16_rows[r * pairs_len..(r + 1) * pairs_len].as_mut_ptr().cast::<u16>();
            unsafe {
                f32_to_bf16_padded(self.w_f32.as_ptr(), dst_u16, k, k_pad);
            }
        }
        for r in 0..n {
            second.decode_row(second_from + r, &mut self.w_f32[..k]);
            let row_idx = n + r;
            let dst_u16 = self.w_bf16_rows[row_idx * pairs_len..(row_idx + 1) * pairs_len]
                .as_mut_ptr()
                .cast::<u16>();
            unsafe {
                f32_to_bf16_padded(self.w_f32.as_ptr(), dst_u16, k, k_pad);
            }
        }
        if 2 * n < 16 {
            self.w_bf16_rows[2 * n * pairs_len..rows_len].fill(0);
        }
        unsafe {
            transpose_b_panel_avx512(self.w_bf16_rows.as_ptr(), panel.as_mut_ptr(), k_tiles, pairs_len);
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
thread_local! {
    static SCRATCH: RefCell<AmxScratch> = RefCell::new(AmxScratch::new());
}

/// IEEE-754 round-to-nearest-even F32 -> BF16 conversion matching Intel
/// `vcvtne2ps2bf16`: preserves quiet NaNs, quiets signaling NaNs (e.g.
/// `0x7f80_0001` -> `0x7fc0`, never `+inf`), and flushes F32 subnormals to
/// signed zero.
#[inline(always)]
fn f32_to_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        ((bits >> 16) | 0x0040) as u16
    } else if (bits & 0x7F80_0000) == 0 {
        // Match `vcvtne2ps2bf16` input denormal flush-to-zero (preserving sign).
        ((bits >> 16) & 0x8000) as u16
    } else {
        let lsb = (bits >> 16) & 1;
        (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
    }
}

/// Converts `len` F32 values at `src` into BF16 at `dst`, zero-padding
/// `len..k_pad` (`k_pad` is a multiple of 32).
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
unsafe fn f32_to_bf16_padded(src: *const f32, dst: *mut u16, len: usize, k_pad: usize) {
    let full = len & !31;
    let mut i = 0usize;
    while i < full {
        // SAFETY: `i + 32 <= len` and `avx512f + avx512bf16` are enabled.
        unsafe {
            std::arch::asm!(
                "vmovups zmm0, [{s}]",
                "vmovups zmm1, [{s} + 64]",
                "vcvtne2ps2bf16 zmm0, zmm1, zmm0",
                "vmovdqu16 [{d}], zmm0",
                s = in(reg) src.add(i),
                d = in(reg) dst.add(i),
                out("zmm0") _,
                out("zmm1") _,
                options(nostack),
            );
        }
        i += 32;
    }
    while i < len {
        // SAFETY: `i < len <= k_pad`.
        unsafe { *dst.add(i) = f32_to_bf16_rne(*src.add(i)) };
        i += 1;
    }
    while i < k_pad {
        // SAFETY: `i < k_pad`.
        unsafe { *dst.add(i) = 0 };
        i += 1;
    }
}

/// Pre-packs columns `first_k .. first_k + values.len()` of activation row
/// `row` (out of `m` rows of width `k`) into contiguous `16 x 32` BF16 AMX
/// A-tiles at `out_base` (`a_tiles_bytes(m, k)` bytes). `first_k` must be a
/// multiple of 32. If `row == m - 1` and `m % 16 != 0`, zeroes the padding
/// rows `(m % 16)..16` of the same K-tiles.
///
/// # Safety
/// `out_base` points to `a_tiles_bytes(m, k)` writable bytes; no other thread
/// writes row `row`'s bytes (or the tail padding rows when `row == m - 1`)
/// for columns `first_k .. first_k + values.len()`. `available()` must be true.
#[inline]
pub unsafe fn pack_a_row(
    values: &[f32],
    row: usize,
    m: usize,
    first_k: usize,
    k: usize,
    out_base: *mut u8,
) {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        debug_assert!(first_k % A_TILE_K == 0);
        let k_tiles = k.div_ceil(A_TILE_K);
        let m_tile = row / A_TILE_ROWS;
        let m_sub = row % A_TILE_ROWS;
        let tile_row_base = unsafe { out_base.add(m_tile * k_tiles * A_TILE_BYTES) };
        let kp_start = first_k / A_TILE_K;
        let len = values.len();
        let kp_count = len.div_ceil(A_TILE_K);
        let is_tail_pad = row + 1 == m && m_sub + 1 < A_TILE_ROWS;

        for local_kp in 0..kp_count {
            let off = local_kp * A_TILE_K;
            let chunk_len = (len - off).min(A_TILE_K);
            let kp = kp_start + local_kp;
            let dst_tile = unsafe { tile_row_base.add(kp * A_TILE_BYTES) };
            let dst_row = unsafe { dst_tile.add(m_sub * 64).cast::<u16>() };
            unsafe {
                f32_to_bf16_padded(values.as_ptr().add(off), dst_row, chunk_len, A_TILE_K);
            }
            if is_tail_pad {
                let pad_start = (m_sub + 1) * 64;
                unsafe {
                    std::ptr::write_bytes(dst_tile.add(pad_start), 0, A_TILE_BYTES - pad_start);
                }
            }
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        let _ = (values, row, m, first_k, k, out_base);
        unreachable!("amx::pack_a_row called without AMX-BF16");
    }
}

/// In-register AVX-512 16x16 transpose of `u32` (BF16 pairs): reads 16 source
/// rows (`src.add(r * src_stride)` for `r in 0..16`, 16 `u32`s each) and writes
/// 16 contiguous 64-byte `BTileRow`s to `dst[0..16]`.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn transpose_16x16_u32_avx512(src: *const u32, src_stride: usize, dst: *mut BTileRow) {
    use std::arch::x86_64::*;

    // Load 16 rows of 16 u32s.
    let r = [
        unsafe { _mm512_loadu_si512(src.cast()) },
        unsafe { _mm512_loadu_si512(src.add(src_stride).cast()) },
        unsafe { _mm512_loadu_si512(src.add(2 * src_stride).cast()) },
        unsafe { _mm512_loadu_si512(src.add(3 * src_stride).cast()) },
        unsafe { _mm512_loadu_si512(src.add(4 * src_stride).cast()) },
        unsafe { _mm512_loadu_si512(src.add(5 * src_stride).cast()) },
        unsafe { _mm512_loadu_si512(src.add(6 * src_stride).cast()) },
        unsafe { _mm512_loadu_si512(src.add(7 * src_stride).cast()) },
        unsafe { _mm512_loadu_si512(src.add(8 * src_stride).cast()) },
        unsafe { _mm512_loadu_si512(src.add(9 * src_stride).cast()) },
        unsafe { _mm512_loadu_si512(src.add(10 * src_stride).cast()) },
        unsafe { _mm512_loadu_si512(src.add(11 * src_stride).cast()) },
        unsafe { _mm512_loadu_si512(src.add(12 * src_stride).cast()) },
        unsafe { _mm512_loadu_si512(src.add(13 * src_stride).cast()) },
        unsafe { _mm512_loadu_si512(src.add(14 * src_stride).cast()) },
        unsafe { _mm512_loadu_si512(src.add(15 * src_stride).cast()) },
    ];

    // Stage 1: interleave adjacent rows by 32-bit dwords (in-lane).
    let mut t = [r[0]; 16];
    for g in 0..8 {
        t[2 * g] = _mm512_unpacklo_epi32(r[2 * g], r[2 * g + 1]);
        t[2 * g + 1] = _mm512_unpackhi_epi32(r[2 * g], r[2 * g + 1]);
    }

    // Stage 2: interleave by 64-bit qwords (in-lane).
    // Now each 128-bit lane holds 4 transposed elements from 4 consecutive rows.
    let mut u = [t[0]; 16];
    for g in 0..4 {
        let base = 4 * g;
        u[base] = _mm512_unpacklo_epi64(t[base], t[base + 2]);
        u[base + 1] = _mm512_unpackhi_epi64(t[base], t[base + 2]);
        u[base + 2] = _mm512_unpacklo_epi64(t[base + 1], t[base + 3]);
        u[base + 3] = _mm512_unpackhi_epi64(t[base + 1], t[base + 3]);
    }

    // Stages 3 & 4: cross-lane 128-bit shuffles to assemble full 16-element columns.
    for c in 0..4 {
        let v0 = _mm512_shuffle_i32x4::<0x88>(u[c], u[4 + c]);
        let v1 = _mm512_shuffle_i32x4::<0xDD>(u[c], u[4 + c]);
        let v2 = _mm512_shuffle_i32x4::<0x88>(u[8 + c], u[12 + c]);
        let v3 = _mm512_shuffle_i32x4::<0xDD>(u[8 + c], u[12 + c]);
        let o0 = _mm512_shuffle_i32x4::<0x88>(v0, v2);
        let o4 = _mm512_shuffle_i32x4::<0x88>(v1, v3);
        let o8 = _mm512_shuffle_i32x4::<0xDD>(v0, v2);
        let o12 = _mm512_shuffle_i32x4::<0xDD>(v1, v3);
        unsafe {
            _mm512_store_si512(dst.add(c).cast(), o0);
            _mm512_store_si512(dst.add(4 + c).cast(), o4);
            _mm512_store_si512(dst.add(8 + c).cast(), o8);
            _mm512_store_si512(dst.add(12 + c).cast(), o12);
        }
    }
}

/// Transposes all `k_tiles` of 16 BF16 weight rows (`rows_ptr`: `[16][pairs_len]`
/// u32 BF16 pairs) into VNNI-packed B-panel tiles (`panel`: `[k_tiles * 16]`
/// 64-byte `BTileRow`s) using contiguous AVX-512 16x16 transposes.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f")]
unsafe fn transpose_b_panel_avx512(
    rows_ptr: *const u32,
    panel: *mut BTileRow,
    k_tiles: usize,
    pairs_len: usize,
) {
    for kp in 0..k_tiles {
        unsafe {
            transpose_16x16_u32_avx512(rows_ptr.add(kp * 16), pairs_len, panel.add(kp * 16));
        }
    }
}

/// RAII guard that executes `tilerelease` on normal exit or panic unwind so
/// AMX `XTILEDATA` state is never left dirty. Bound to the creating thread
/// (`!Send` + `!Sync`) and refcounted via `AMX_TILE_DEPTH` so nested sessions
/// never release an outer `ldtilecfg` early.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
struct TileGuard {
    _no_send_sync: std::marker::PhantomData<*mut ()>,
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
thread_local! {
    static AMX_TILE_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
impl Drop for TileGuard {
    #[inline(always)]
    fn drop(&mut self) {
        AMX_TILE_DEPTH.with(|depth| {
            let cur = depth.get();
            debug_assert!(cur > 0, "AMX TileGuard depth underflow");
            let next = cur - 1;
            depth.set(next);
            if next == 0 {
                // SAFETY: `TileGuard` is constructed only by `configure_tiles()`
                // on verified `Bf16Engine::AmxBf16` hosts, and `next == 0`
                // guarantees no enclosing session still expects live tiles.
                unsafe {
                    std::arch::asm!("tilerelease", options(nostack));
                }
            }
        });
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[inline(always)]
#[must_use]
unsafe fn configure_tiles() -> TileGuard {
    AMX_TILE_DEPTH.with(|depth| {
        let cur = depth.get();
        if cur == 0 {
            let mut cfg = TileCfg {
                palette_id: 1,
                start_row: 0,
                reserved_0: [0; 14],
                colsb: [0; 16],
                rows: [0; 16],
            };
            for t in 0..8 {
                cfg.colsb[t] = 64;
                cfg.rows[t] = 16;
            }
            unsafe {
                std::arch::asm!(
                    "ldtilecfg [{cfg}]",
                    cfg = in(reg) &cfg,
                    options(nostack),
                );
            }
        }
        depth.set(cur.checked_add(1).expect("AMX TileGuard depth overflow"));
    });
    TileGuard {
        _no_send_sync: std::marker::PhantomData,
    }
}

/// Executes one 2x2 AMX-BF16 pass over `1` or `2` M-tiles (`a0`, optional `a1`)
/// against `2` B-panels (`b0`, `b1`) for `k_len` k-tiles, either zeroing or
/// accumulating (`accumulate`) into `(c00, c01, c10, c11)` with zero register
/// hazards (`tmm4, tmm5` for A, `tmm6, tmm7` for B, `tmm0..tmm3` for C).
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_block_2x2_acc(
    a0: *const u8,
    a1: Option<*const u8>,
    b0: *const u8,
    b1: *const u8,
    k_len: usize,
    accumulate: bool,
    c00: &mut AlignedF32<256>,
    c01: &mut AlignedF32<256>,
    c10: &mut AlignedF32<256>,
    c11: &mut AlignedF32<256>,
) {
    let stride64: usize = 64;
    if let Some(a1) = a1 {
        if accumulate {
            unsafe {
                std::arch::asm!(
                    "tileloadd tmm0, [{c0} + {st}*1]",
                    "tileloadd tmm1, [{c1} + {st}*1]",
                    "tileloadd tmm2, [{c2} + {st}*1]",
                    "tileloadd tmm3, [{c3} + {st}*1]",
                    c0 = in(reg) c00.0.as_ptr(),
                    c1 = in(reg) c01.0.as_ptr(),
                    c2 = in(reg) c10.0.as_ptr(),
                    c3 = in(reg) c11.0.as_ptr(),
                    st = in(reg) stride64,
                    options(nostack),
                );
            }
        } else {
            unsafe {
                std::arch::asm!(
                    "tilezero tmm0",
                    "tilezero tmm1",
                    "tilezero tmm2",
                    "tilezero tmm3",
                    options(nostack),
                );
            }
        }
        if k_len > 0 {
            let (mut pa0, mut pa1, mut pb0, mut pb1, mut cnt) = (a0, a1, b0, b1, k_len);
            unsafe {
                std::arch::asm!(
                    "2:",
                    "tileloadd tmm4, [{a0} + {st}*1]",
                    "tileloadd tmm6, [{b0} + {st}*1]",
                    "tdpbf16ps tmm0, tmm4, tmm6",
                    "tileloadd tmm7, [{b1} + {st}*1]",
                    "tdpbf16ps tmm1, tmm4, tmm7",
                    "tileloadd tmm5, [{a1} + {st}*1]",
                    "tdpbf16ps tmm2, tmm5, tmm6",
                    "tdpbf16ps tmm3, tmm5, tmm7",
                    "add {a0}, 1024",
                    "add {a1}, 1024",
                    "add {b0}, 1024",
                    "add {b1}, 1024",
                    "dec {cnt}",
                    "jnz 2b",
                    a0 = inout(reg) pa0,
                    a1 = inout(reg) pa1,
                    b0 = inout(reg) pb0,
                    b1 = inout(reg) pb1,
                    cnt = inout(reg) cnt,
                    st = in(reg) stride64,
                    options(nostack),
                );
            }
            let _ = (pa0, pa1, pb0, pb1, cnt);
        }
        unsafe {
            std::arch::asm!(
                "tilestored [{c0} + {st}*1], tmm0",
                "tilestored [{c1} + {st}*1], tmm1",
                "tilestored [{c2} + {st}*1], tmm2",
                "tilestored [{c3} + {st}*1], tmm3",
                c0 = in(reg) c00.0.as_mut_ptr(),
                c1 = in(reg) c01.0.as_mut_ptr(),
                c2 = in(reg) c10.0.as_mut_ptr(),
                c3 = in(reg) c11.0.as_mut_ptr(),
                st = in(reg) stride64,
                options(nostack),
            );
        }
    } else {
        if accumulate {
            unsafe {
                std::arch::asm!(
                    "tileloadd tmm0, [{c0} + {st}*1]",
                    "tileloadd tmm1, [{c1} + {st}*1]",
                    c0 = in(reg) c00.0.as_ptr(),
                    c1 = in(reg) c01.0.as_ptr(),
                    st = in(reg) stride64,
                    options(nostack),
                );
            }
        } else {
            unsafe {
                std::arch::asm!(
                    "tilezero tmm0",
                    "tilezero tmm1",
                    options(nostack),
                );
            }
        }
        if k_len > 0 {
            let (mut pa0, mut pb0, mut pb1, mut cnt) = (a0, b0, b1, k_len);
            unsafe {
                std::arch::asm!(
                    "2:",
                    "tileloadd tmm4, [{a0} + {st}*1]",
                    "tileloadd tmm6, [{b0} + {st}*1]",
                    "tdpbf16ps tmm0, tmm4, tmm6",
                    "tileloadd tmm7, [{b1} + {st}*1]",
                    "tdpbf16ps tmm1, tmm4, tmm7",
                    "add {a0}, 1024",
                    "add {b0}, 1024",
                    "add {b1}, 1024",
                    "dec {cnt}",
                    "jnz 2b",
                    a0 = inout(reg) pa0,
                    b0 = inout(reg) pb0,
                    b1 = inout(reg) pb1,
                    cnt = inout(reg) cnt,
                    st = in(reg) stride64,
                    options(nostack),
                );
            }
            let _ = (pa0, pb0, pb1, cnt);
        }
        unsafe {
            std::arch::asm!(
                "tilestored [{c0} + {st}*1], tmm0",
                "tilestored [{c1} + {st}*1], tmm1",
                c0 = in(reg) c00.0.as_mut_ptr(),
                c1 = in(reg) c01.0.as_mut_ptr(),
                st = in(reg) stride64,
                options(nostack),
            );
        }
    }
}

/// Executes one 2x1 AMX-BF16 pass for an odd trailing B-panel `b0` over `1` or
/// `2` M-tiles (`a0`, optional `a1`) for `k_len` k-tiles, zeroing or
/// accumulating (`accumulate`) into `(c0, c1)`.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[inline(always)]
unsafe fn gemm_block_2x1_acc(
    a0: *const u8,
    a1: Option<*const u8>,
    b0: *const u8,
    k_len: usize,
    accumulate: bool,
    c0: &mut AlignedF32<256>,
    c1: &mut AlignedF32<256>,
) {
    let stride64: usize = 64;
    if let Some(a1) = a1 {
        if accumulate {
            unsafe {
                std::arch::asm!(
                    "tileloadd tmm0, [{c0} + {st}*1]",
                    "tileloadd tmm1, [{c1} + {st}*1]",
                    c0 = in(reg) c0.0.as_ptr(),
                    c1 = in(reg) c1.0.as_ptr(),
                    st = in(reg) stride64,
                    options(nostack),
                );
            }
        } else {
            unsafe {
                std::arch::asm!(
                    "tilezero tmm0",
                    "tilezero tmm1",
                    options(nostack),
                );
            }
        }
        if k_len > 0 {
            let (mut pa0, mut pa1, mut pb0, mut cnt) = (a0, a1, b0, k_len);
            unsafe {
                std::arch::asm!(
                    "2:",
                    "tileloadd tmm4, [{a0} + {st}*1]",
                    "tileloadd tmm6, [{b0} + {st}*1]",
                    "tdpbf16ps tmm0, tmm4, tmm6",
                    "tileloadd tmm5, [{a1} + {st}*1]",
                    "tdpbf16ps tmm1, tmm5, tmm6",
                    "add {a0}, 1024",
                    "add {a1}, 1024",
                    "add {b0}, 1024",
                    "dec {cnt}",
                    "jnz 2b",
                    a0 = inout(reg) pa0,
                    a1 = inout(reg) pa1,
                    b0 = inout(reg) pb0,
                    cnt = inout(reg) cnt,
                    st = in(reg) stride64,
                    options(nostack),
                );
            }
            let _ = (pa0, pa1, pb0, cnt);
        }
        unsafe {
            std::arch::asm!(
                "tilestored [{c0} + {st}*1], tmm0",
                "tilestored [{c1} + {st}*1], tmm1",
                c0 = in(reg) c0.0.as_mut_ptr(),
                c1 = in(reg) c1.0.as_mut_ptr(),
                st = in(reg) stride64,
                options(nostack),
            );
        }
    } else {
        if accumulate {
            unsafe {
                std::arch::asm!(
                    "tileloadd tmm0, [{c0} + {st}*1]",
                    c0 = in(reg) c0.0.as_ptr(),
                    st = in(reg) stride64,
                    options(nostack),
                );
            }
        } else {
            unsafe {
                std::arch::asm!("tilezero tmm0", options(nostack));
            }
        }
        if k_len > 0 {
            let (mut pa0, mut pb0, mut cnt) = (a0, b0, k_len);
            unsafe {
                std::arch::asm!(
                    "2:",
                    "tileloadd tmm4, [{a0} + {st}*1]",
                    "tileloadd tmm6, [{b0} + {st}*1]",
                    "tdpbf16ps tmm0, tmm4, tmm6",
                    "add {a0}, 1024",
                    "add {b0}, 1024",
                    "dec {cnt}",
                    "jnz 2b",
                    a0 = inout(reg) pa0,
                    b0 = inout(reg) pb0,
                    cnt = inout(reg) cnt,
                    st = in(reg) stride64,
                    options(nostack),
                );
            }
            let _ = (pa0, pb0, cnt);
        }
        unsafe {
            std::arch::asm!(
                "tilestored [{c0} + {st}*1], tmm0",
                c0 = in(reg) c0.0.as_mut_ptr(),
                st = in(reg) stride64,
                options(nostack),
            );
        }
    }
}

/// AVX-512 BF16 (`vdpbf16ps`) 8x32 kernel: multiplies 8 consecutive rows of
/// one A-tile (`a_row8`) against 2 B-panels (`b0, b1`) across all `k_tiles`,
/// keeping all 16 ZMM accumulators (`zmm0..zmm15`) in registers for the full K.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
unsafe fn gemm_8x32_avx512(
    mut a_ptr: *const u8,
    mut b0_ptr: *const u8,
    mut b1_ptr: *const u8,
    mut k_tiles: usize,
    c0: *mut f32,
    c1: *mut f32,
) {
    if k_tiles == 0 {
        unsafe {
            std::ptr::write_bytes(c0, 0, 128);
            std::ptr::write_bytes(c1, 0, 128);
        }
        return;
    }
    let mut ap: *const u8;
    let mut p: usize;
    unsafe {
        std::arch::asm!(
            "vxorps zmm0, zmm0, zmm0",
            "vxorps zmm1, zmm1, zmm1",
            "vxorps zmm2, zmm2, zmm2",
            "vxorps zmm3, zmm3, zmm3",
            "vxorps zmm4, zmm4, zmm4",
            "vxorps zmm5, zmm5, zmm5",
            "vxorps zmm6, zmm6, zmm6",
            "vxorps zmm7, zmm7, zmm7",
            "vxorps zmm8, zmm8, zmm8",
            "vxorps zmm9, zmm9, zmm9",
            "vxorps zmm10, zmm10, zmm10",
            "vxorps zmm11, zmm11, zmm11",
            "vxorps zmm12, zmm12, zmm12",
            "vxorps zmm13, zmm13, zmm13",
            "vxorps zmm14, zmm14, zmm14",
            "vxorps zmm15, zmm15, zmm15",
            "2:",
            "mov {p}, 16",
            "mov {ap}, {a}",
            "3:",
            "vmovdqa32 zmm16, [{b0}]",
            "vmovdqa32 zmm17, [{b1}]",
            "vdpbf16ps zmm0, zmm16, dword ptr [{ap} + 0]{{1to16}}",
            "vdpbf16ps zmm1, zmm16, dword ptr [{ap} + 64]{{1to16}}",
            "vdpbf16ps zmm2, zmm16, dword ptr [{ap} + 128]{{1to16}}",
            "vdpbf16ps zmm3, zmm16, dword ptr [{ap} + 192]{{1to16}}",
            "vdpbf16ps zmm4, zmm16, dword ptr [{ap} + 256]{{1to16}}",
            "vdpbf16ps zmm5, zmm16, dword ptr [{ap} + 320]{{1to16}}",
            "vdpbf16ps zmm6, zmm16, dword ptr [{ap} + 384]{{1to16}}",
            "vdpbf16ps zmm7, zmm16, dword ptr [{ap} + 448]{{1to16}}",
            "vdpbf16ps zmm8, zmm17, dword ptr [{ap} + 0]{{1to16}}",
            "vdpbf16ps zmm9, zmm17, dword ptr [{ap} + 64]{{1to16}}",
            "vdpbf16ps zmm10, zmm17, dword ptr [{ap} + 128]{{1to16}}",
            "vdpbf16ps zmm11, zmm17, dword ptr [{ap} + 192]{{1to16}}",
            "vdpbf16ps zmm12, zmm17, dword ptr [{ap} + 256]{{1to16}}",
            "vdpbf16ps zmm13, zmm17, dword ptr [{ap} + 320]{{1to16}}",
            "vdpbf16ps zmm14, zmm17, dword ptr [{ap} + 384]{{1to16}}",
            "vdpbf16ps zmm15, zmm17, dword ptr [{ap} + 448]{{1to16}}",
            "add {ap}, 4",
            "add {b0}, 64",
            "add {b1}, 64",
            "dec {p}",
            "jnz 3b",
            "add {a}, 1024",
            "dec {k}",
            "jnz 2b",
            "vmovups [{c0} + 0], zmm0",
            "vmovups [{c0} + 64], zmm1",
            "vmovups [{c0} + 128], zmm2",
            "vmovups [{c0} + 192], zmm3",
            "vmovups [{c0} + 256], zmm4",
            "vmovups [{c0} + 320], zmm5",
            "vmovups [{c0} + 384], zmm6",
            "vmovups [{c0} + 448], zmm7",
            "vmovups [{c1} + 0], zmm8",
            "vmovups [{c1} + 64], zmm9",
            "vmovups [{c1} + 128], zmm10",
            "vmovups [{c1} + 192], zmm11",
            "vmovups [{c1} + 256], zmm12",
            "vmovups [{c1} + 320], zmm13",
            "vmovups [{c1} + 384], zmm14",
            "vmovups [{c1} + 448], zmm15",
            a = inout(reg) a_ptr,
            b0 = inout(reg) b0_ptr,
            b1 = inout(reg) b1_ptr,
            k = inout(reg) k_tiles,
            ap = out(reg) ap,
            p = out(reg) p,
            c0 = in(reg) c0,
            c1 = in(reg) c1,
            out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
            out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
            out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
            out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
            out("zmm16") _, out("zmm17") _,
            options(nostack),
        );
    }
    let _ = (a_ptr, b0_ptr, b1_ptr, k_tiles, ap, p);
}

/// AVX-512 BF16 (`vdpbf16ps`) 16x16 kernel: multiplies all 16 rows of one
/// A-tile against 1 B-panel (`b0`) across all `k_tiles`.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
unsafe fn gemm_16x16_avx512(
    mut a_ptr: *const u8,
    mut b0_ptr: *const u8,
    mut k_tiles: usize,
    c0: *mut f32,
) {
    if k_tiles == 0 {
        unsafe { std::ptr::write_bytes(c0, 0, 256) };
        return;
    }
    let mut ap: *const u8;
    let mut p: usize;
    unsafe {
        std::arch::asm!(
            "vxorps zmm0, zmm0, zmm0",
            "vxorps zmm1, zmm1, zmm1",
            "vxorps zmm2, zmm2, zmm2",
            "vxorps zmm3, zmm3, zmm3",
            "vxorps zmm4, zmm4, zmm4",
            "vxorps zmm5, zmm5, zmm5",
            "vxorps zmm6, zmm6, zmm6",
            "vxorps zmm7, zmm7, zmm7",
            "vxorps zmm8, zmm8, zmm8",
            "vxorps zmm9, zmm9, zmm9",
            "vxorps zmm10, zmm10, zmm10",
            "vxorps zmm11, zmm11, zmm11",
            "vxorps zmm12, zmm12, zmm12",
            "vxorps zmm13, zmm13, zmm13",
            "vxorps zmm14, zmm14, zmm14",
            "vxorps zmm15, zmm15, zmm15",
            "2:",
            "mov {p}, 16",
            "mov {ap}, {a}",
            "3:",
            "vmovdqa32 zmm16, [{b0}]",
            "vdpbf16ps zmm0, zmm16, dword ptr [{ap} + 0]{{1to16}}",
            "vdpbf16ps zmm1, zmm16, dword ptr [{ap} + 64]{{1to16}}",
            "vdpbf16ps zmm2, zmm16, dword ptr [{ap} + 128]{{1to16}}",
            "vdpbf16ps zmm3, zmm16, dword ptr [{ap} + 192]{{1to16}}",
            "vdpbf16ps zmm4, zmm16, dword ptr [{ap} + 256]{{1to16}}",
            "vdpbf16ps zmm5, zmm16, dword ptr [{ap} + 320]{{1to16}}",
            "vdpbf16ps zmm6, zmm16, dword ptr [{ap} + 384]{{1to16}}",
            "vdpbf16ps zmm7, zmm16, dword ptr [{ap} + 448]{{1to16}}",
            "vdpbf16ps zmm8, zmm16, dword ptr [{ap} + 512]{{1to16}}",
            "vdpbf16ps zmm9, zmm16, dword ptr [{ap} + 576]{{1to16}}",
            "vdpbf16ps zmm10, zmm16, dword ptr [{ap} + 640]{{1to16}}",
            "vdpbf16ps zmm11, zmm16, dword ptr [{ap} + 704]{{1to16}}",
            "vdpbf16ps zmm12, zmm16, dword ptr [{ap} + 768]{{1to16}}",
            "vdpbf16ps zmm13, zmm16, dword ptr [{ap} + 832]{{1to16}}",
            "vdpbf16ps zmm14, zmm16, dword ptr [{ap} + 896]{{1to16}}",
            "vdpbf16ps zmm15, zmm16, dword ptr [{ap} + 960]{{1to16}}",
            "add {ap}, 4",
            "add {b0}, 64",
            "dec {p}",
            "jnz 3b",
            "add {a}, 1024",
            "dec {k}",
            "jnz 2b",
            "vmovups [{c0} + 0], zmm0",
            "vmovups [{c0} + 64], zmm1",
            "vmovups [{c0} + 128], zmm2",
            "vmovups [{c0} + 192], zmm3",
            "vmovups [{c0} + 256], zmm4",
            "vmovups [{c0} + 320], zmm5",
            "vmovups [{c0} + 384], zmm6",
            "vmovups [{c0} + 448], zmm7",
            "vmovups [{c0} + 512], zmm8",
            "vmovups [{c0} + 576], zmm9",
            "vmovups [{c0} + 640], zmm10",
            "vmovups [{c0} + 704], zmm11",
            "vmovups [{c0} + 768], zmm12",
            "vmovups [{c0} + 832], zmm13",
            "vmovups [{c0} + 896], zmm14",
            "vmovups [{c0} + 960], zmm15",
            a = inout(reg) a_ptr,
            b0 = inout(reg) b0_ptr,
            k = inout(reg) k_tiles,
            ap = out(reg) ap,
            p = out(reg) p,
            c0 = in(reg) c0,
            out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
            out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
            out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
            out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
            out("zmm16") _,
            options(nostack),
        );
    }
    let _ = (a_ptr, b0_ptr, k_tiles, ap, p);
}

/// Core AMX-BF16 GEMM for 1 B-panel (`n <= 16`) using 4 C-tiles (`tmm0..tmm3`)
/// and 2 ping-pong A-tiles (`tmm4, tmm5`) to eliminate `tmm` WAW stalls.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
unsafe fn run_amx_bf16_1panel(
    a_tiles: *const u8,
    b0: *const u8,
    m: usize,
    k_tiles: usize,
    mut write_tile: impl FnMut(usize, usize, &[f32; 256]),
) {
    let m_tile_stride = k_tiles * A_TILE_BYTES;
    match engine() {
        Bf16Engine::None => unreachable!("run_amx_bf16_1panel requires AVX-512 BF16 or AMX-BF16"),
        Bf16Engine::Avx512Bf16 => {
            let mut c0 = AlignedF32([0.0f32; 256]);
            let mut m_blk = 0usize;
            let mut m_tile_idx = 0usize;
            while m_blk < m {
                let rows_in_tile = (m - m_blk).min(16);
                let a0 = unsafe { a_tiles.add(m_tile_idx * m_tile_stride) };
                unsafe { gemm_16x16_avx512(a0, b0, k_tiles, c0.0.as_mut_ptr()) };
                write_tile(m_blk, rows_in_tile, &c0.0);
                m_blk += 16;
                m_tile_idx += 1;
            }
            return;
        }
        Bf16Engine::AmxBf16 => {}
    }
    let _tile_guard = unsafe { configure_tiles() };
    let mut c = [
        AlignedF32([0.0f32; 256]),
        AlignedF32([0.0f32; 256]),
        AlignedF32([0.0f32; 256]),
        AlignedF32([0.0f32; 256]),
    ];
    let stride64: usize = 64;

    let mut m_blk = 0usize;
    let mut m_tile_idx = 0usize;
    while m_blk < m {
        let rows_rem = m - m_blk;
        let num_tiles = rows_rem.div_ceil(16).min(4);
        let a_base = unsafe { a_tiles.add(m_tile_idx * m_tile_stride) };

        if num_tiles == 4 {
            unsafe {
                std::arch::asm!(
                    "tilezero tmm0",
                    "tilezero tmm1",
                    "tilezero tmm2",
                    "tilezero tmm3",
                    options(nostack),
                );
            }
            let a0 = a_base;
            let a1 = unsafe { a_base.add(m_tile_stride) };
            let a2 = unsafe { a_base.add(2 * m_tile_stride) };
            let a3 = unsafe { a_base.add(3 * m_tile_stride) };
            for kp in 0..k_tiles {
                let k_off = kp * A_TILE_BYTES;
                unsafe {
                    std::arch::asm!(
                        "tileloadd tmm7, [{b} + {st}*1]",
                        "tileloadd tmm4, [{a0} + {st}*1]",
                        "tileloadd tmm5, [{a1} + {st}*1]",
                        "tdpbf16ps tmm0, tmm4, tmm7",
                        "tileloadd tmm4, [{a2} + {st}*1]",
                        "tdpbf16ps tmm1, tmm5, tmm7",
                        "tileloadd tmm5, [{a3} + {st}*1]",
                        "tdpbf16ps tmm2, tmm4, tmm7",
                        "tdpbf16ps tmm3, tmm5, tmm7",
                        b = in(reg) b0.add(k_off),
                        a0 = in(reg) a0.add(k_off),
                        a1 = in(reg) a1.add(k_off),
                        a2 = in(reg) a2.add(k_off),
                        a3 = in(reg) a3.add(k_off),
                        st = in(reg) stride64,
                        options(nostack),
                    );
                }
            }
            unsafe {
                std::arch::asm!(
                    "tilestored [{c0} + {st}*1], tmm0",
                    "tilestored [{c1} + {st}*1], tmm1",
                    "tilestored [{c2} + {st}*1], tmm2",
                    "tilestored [{c3} + {st}*1], tmm3",
                    c0 = in(reg) c[0].0.as_mut_ptr(),
                    c1 = in(reg) c[1].0.as_mut_ptr(),
                    c2 = in(reg) c[2].0.as_mut_ptr(),
                    c3 = in(reg) c[3].0.as_mut_ptr(),
                    st = in(reg) stride64,
                    options(nostack),
                );
            }
        } else {
            unsafe {
                match num_tiles {
                    3 => std::arch::asm!(
                        "tilezero tmm0",
                        "tilezero tmm1",
                        "tilezero tmm2",
                        options(nostack),
                    ),
                    2 => std::arch::asm!(
                        "tilezero tmm0",
                        "tilezero tmm1",
                        options(nostack),
                    ),
                    _ => std::arch::asm!(
                        "tilezero tmm0",
                        options(nostack),
                    ),
                }
            }
            for kp in 0..k_tiles {
                let k_off = kp * A_TILE_BYTES;
                unsafe {
                    std::arch::asm!(
                        "tileloadd tmm7, [{b} + {st}*1]",
                        b = in(reg) b0.add(k_off),
                        st = in(reg) stride64,
                        options(nostack),
                    );
                }
                for t in 0..num_tiles {
                    unsafe {
                        let a_ptr = a_base.add(t * m_tile_stride + k_off);
                        match t {
                            0 => std::arch::asm!(
                                "tileloadd tmm4, [{a} + {st}*1]",
                                "tdpbf16ps tmm0, tmm4, tmm7",
                                a = in(reg) a_ptr,
                                st = in(reg) stride64,
                                options(nostack),
                            ),
                            1 => std::arch::asm!(
                                "tileloadd tmm5, [{a} + {st}*1]",
                                "tdpbf16ps tmm1, tmm5, tmm7",
                                a = in(reg) a_ptr,
                                st = in(reg) stride64,
                                options(nostack),
                            ),
                            _ => std::arch::asm!(
                                "tileloadd tmm4, [{a} + {st}*1]",
                                "tdpbf16ps tmm2, tmm4, tmm7",
                                a = in(reg) a_ptr,
                                st = in(reg) stride64,
                                options(nostack),
                            ),
                        }
                    }
                }
            }
            for t in 0..num_tiles {
                unsafe {
                    let c_ptr = c[t].0.as_mut_ptr();
                    match t {
                        0 => std::arch::asm!(
                            "tilestored [{c} + {st}*1], tmm0",
                            c = in(reg) c_ptr,
                            st = in(reg) stride64,
                            options(nostack),
                        ),
                        1 => std::arch::asm!(
                            "tilestored [{c} + {st}*1], tmm1",
                            c = in(reg) c_ptr,
                            st = in(reg) stride64,
                            options(nostack),
                        ),
                        _ => std::arch::asm!(
                            "tilestored [{c} + {st}*1], tmm2",
                            c = in(reg) c_ptr,
                            st = in(reg) stride64,
                            options(nostack),
                        ),
                    }
                }
            }
        }

        for t in 0..num_tiles {
            let rows_in_tile = (rows_rem - t * 16).min(16);
            write_tile(m_blk + t * 16, rows_in_tile, &c[t].0);
        }
        m_blk += num_tiles * 16;
        m_tile_idx += num_tiles;
    }

    drop(_tile_guard);
}

/// Core BF16 multi-panel GEMM over `num_panels` (`2..=MAX_PANELS`) B-panels:
/// blocks M in chunks of up to `M_BLK_TILES` (`512` rows) and runs `K_TILES_BLK`
/// (`32` K-tiles = `32 KB` per B-panel) as the outer loop over M-tile pairs and
/// B-panel pairs, keeping both the active B-panel K-strip and `(a0, a1)` hot in
/// L2 across all M rows while preserving exact increasing K accumulation order
/// and issuing `configure_tiles()` / `tilerelease` once per work item.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
unsafe fn run_amx_bf16_panels(
    a_tiles: *const u8,
    b_ptrs: &[*const u8],
    m: usize,
    k_tiles: usize,
    c_tiles: &mut Vec<AlignedF32<256>>,
    mut write_tile: impl FnMut(usize, usize, &[AlignedF32<256>]),
) {
    let num_panels = b_ptrs.len();
    debug_assert!((2..=MAX_PANELS).contains(&num_panels));
    let m_tile_stride = k_tiles * A_TILE_BYTES;
    match engine() {
        Bf16Engine::None => unreachable!("run_amx_bf16_panels requires AVX-512 BF16 or AMX-BF16"),
        Bf16Engine::Avx512Bf16 => {
            if c_tiles.len() < num_panels {
                c_tiles.resize(num_panels, AlignedF32([0.0f32; 256]));
            }
            let c_lo = &mut c_tiles[..num_panels];
            let mut m_blk = 0usize;
            let mut m_tile_idx = 0usize;
            while m_blk < m {
                let rows_in_tile = (m - m_blk).min(16);
                let a0 = unsafe { a_tiles.add(m_tile_idx * m_tile_stride) };
                let mut p = 0usize;
                while p + 1 < num_panels {
                    unsafe {
                        gemm_8x32_avx512(
                            a0,
                            b_ptrs[p],
                            b_ptrs[p + 1],
                            k_tiles,
                            c_lo[p].0.as_mut_ptr(),
                            c_lo[p + 1].0.as_mut_ptr(),
                        );
                        if rows_in_tile > 8 {
                            gemm_8x32_avx512(
                                a0.add(8 * 64),
                                b_ptrs[p],
                                b_ptrs[p + 1],
                                k_tiles,
                                c_lo[p].0.as_mut_ptr().add(128),
                                c_lo[p + 1].0.as_mut_ptr().add(128),
                            );
                        }
                    }
                    p += 2;
                }
                if p < num_panels {
                    unsafe {
                        gemm_16x16_avx512(a0, b_ptrs[p], k_tiles, c_lo[p].0.as_mut_ptr());
                    }
                }
                write_tile(m_blk, rows_in_tile, c_lo);
                m_blk += 16;
                m_tile_idx += 1;
            }
            return;
        }
        Bf16Engine::AmxBf16 => {}
    }

    let max_m_tiles = m.div_ceil(16).min(M_BLK_TILES);
    let needed = max_m_tiles * num_panels;
    if c_tiles.len() < needed {
        c_tiles.resize(needed, AlignedF32([0.0f32; 256]));
    }

    let _tile_guard = unsafe { configure_tiles() };

    let mut m_start = 0usize;
    let mut m_tile_base = 0usize;
    while m_start < m {
        let m_block_rows = (m - m_start).min(M_BLK_TILES * 16);
        let m_block_tiles = m_block_rows.div_ceil(16);
        let c_block = &mut c_tiles[..m_block_tiles * num_panels];

        if k_tiles == 0 {
            for tile in c_block.iter_mut() {
                tile.0.fill(0.0);
            }
        } else {
            let mut kb = 0usize;
            while kb < k_tiles {
                let k_len = (k_tiles - kb).min(K_TILES_BLK);
                let k_off = kb * A_TILE_BYTES;
                let acc = kb > 0;

                let mut mt = 0usize;
                while mt < m_block_tiles {
                    let has_second = mt + 1 < m_block_tiles;
                    let a0_k = unsafe { a_tiles.add((m_tile_base + mt) * m_tile_stride + k_off) };
                    let a1_k = has_second.then(|| unsafe { a0_k.add(m_tile_stride) });

                    if has_second {
                        let (lo_all, hi_all) = c_block[mt * num_panels..(mt + 2) * num_panels]
                            .split_at_mut(num_panels);
                        let mut p = 0usize;
                        while p + 1 < num_panels {
                            let (lo_left, lo_right) = lo_all.split_at_mut(p + 1);
                            let (hi_left, hi_right) = hi_all.split_at_mut(p + 1);
                            unsafe {
                                gemm_block_2x2_acc(
                                    a0_k,
                                    a1_k,
                                    b_ptrs[p].add(k_off),
                                    b_ptrs[p + 1].add(k_off),
                                    k_len,
                                    acc,
                                    &mut lo_left[p],
                                    &mut lo_right[0],
                                    &mut hi_left[p],
                                    &mut hi_right[0],
                                );
                            }
                            p += 2;
                        }
                        if p < num_panels {
                            unsafe {
                                gemm_block_2x1_acc(
                                    a0_k,
                                    a1_k,
                                    b_ptrs[p].add(k_off),
                                    k_len,
                                    acc,
                                    &mut lo_all[p],
                                    &mut hi_all[p],
                                );
                            }
                        }
                        mt += 2;
                    } else {
                        let lo_all = &mut c_block[mt * num_panels..(mt + 1) * num_panels];
                        let mut dummy_hi = AlignedF32([0.0f32; 256]);
                        let mut dummy_hi2 = AlignedF32([0.0f32; 256]);
                        let mut p = 0usize;
                        while p + 1 < num_panels {
                            let (lo_left, lo_right) = lo_all.split_at_mut(p + 1);
                            unsafe {
                                gemm_block_2x2_acc(
                                    a0_k,
                                    None,
                                    b_ptrs[p].add(k_off),
                                    b_ptrs[p + 1].add(k_off),
                                    k_len,
                                    acc,
                                    &mut lo_left[p],
                                    &mut lo_right[0],
                                    &mut dummy_hi,
                                    &mut dummy_hi2,
                                );
                            }
                            p += 2;
                        }
                        if p < num_panels {
                            unsafe {
                                gemm_block_2x1_acc(
                                    a0_k,
                                    None,
                                    b_ptrs[p].add(k_off),
                                    k_len,
                                    acc,
                                    &mut lo_all[p],
                                    &mut dummy_hi,
                                );
                            }
                        }
                        mt += 1;
                    }
                }
                kb += k_len;
            }
        }

        for mt in 0..m_block_tiles {
            let row_base = m_start + mt * 16;
            let rows_in_tile = (m - row_base).min(16);
            write_tile(
                row_base,
                rows_in_tile,
                &c_block[mt * num_panels..(mt + 1) * num_panels],
            );
        }
        m_start += m_block_rows;
        m_tile_base += m_block_tiles;
    }

    drop(_tile_guard);
}

/// Projects `n` (`<= MAX_TILE_N`) weight rows `first..first+n` against all `m`
/// pre-packed AMX-BF16 activation rows `a_tiles` (`a_tiles_bytes(m, k)` bytes),
/// decoding weights once and streaming each activation row's `n` outputs to
/// `publish(row, projected)`.
#[inline]
pub fn tile_bf16_stream(
    weights: &Weights<'_>,
    first: usize,
    n: usize,
    a_tiles: &[u8],
    m: usize,
    mut publish: impl FnMut(usize, &[f32]),
) {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        assert!(available(), "amx::tile_bf16_stream requires AVX-512 BF16 or AMX-BF16");
        let k = weights.k();
        assert!(n <= MAX_TILE_N && a_tiles.len() == a_tiles_bytes(m, k));
        if n == 0 || m == 0 {
            return;
        }
        let k_tiles = k.div_ceil(A_TILE_K);
        let k_pad = k_tiles * A_TILE_K;

        SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            if n <= 16 {
                sc.prepare_panel(0, weights, first, n, k, k_tiles, k_pad);
                unsafe {
                    run_amx_bf16_1panel(
                        a_tiles.as_ptr(),
                        sc.b_panels[0].as_ptr().cast::<u8>(),
                        m,
                        k_tiles,
                        |m_row, rows_in_tile, c| {
                            for r in 0..rows_in_tile {
                                publish(m_row + r, &c[r * 16..r * 16 + n]);
                            }
                        },
                    );
                }
            } else {
                let num_panels = n.div_ceil(16);
                for p in 0..num_panels {
                    let cols = (n - p * 16).min(16);
                    sc.prepare_panel(p, weights, first + p * 16, cols, k, k_tiles, k_pad);
                }
                let mut b_ptrs = [std::ptr::null::<u8>(); MAX_PANELS];
                for p in 0..num_panels {
                    b_ptrs[p] = sc.b_panels[p].as_ptr().cast::<u8>();
                }
                let mut row_buf = [0.0f32; MAX_TILE_N];
                unsafe {
                    run_amx_bf16_panels(
                        a_tiles.as_ptr(),
                        &b_ptrs[..num_panels],
                        m,
                        k_tiles,
                        &mut sc.c_tiles,
                        |m_row, rows_in_tile, panel_cs| {
                            for r in 0..rows_in_tile {
                                for (p, c_panel) in panel_cs.iter().enumerate() {
                                    let cols = (n - p * 16).min(16);
                                    row_buf[p * 16..p * 16 + cols]
                                        .copy_from_slice(&c_panel.0[r * 16..r * 16 + cols]);
                                }
                                publish(m_row + r, &row_buf[..n]);
                            }
                        },
                    );
                }
            }
        });
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        let _ = (weights, first, n, a_tiles, m, &mut publish);
        unreachable!("amx::tile_bf16_stream called without AMX-BF16");
    }
}

/// Projects `n` (`<= MAX_TILE_N`) weight rows `first..first+n` against `m`
/// pre-packed AMX-BF16 activation rows `a_tiles` (`a_tiles_bytes(m, k)` bytes)
/// into `out` (`m * n`).
#[inline]
pub fn tile_bf16(weights: &Weights<'_>, first: usize, a_tiles: &[u8], m: usize, out: &mut [f32]) {
    let n = out.len() / m;
    assert_eq!(n * m, out.len());
    tile_bf16_stream(weights, first, n, a_tiles, m, |row, projected| {
        out[row * n..(row + 1) * n].copy_from_slice(projected);
    });
}

/// Projects two paired weight blocks (`n <= MAX_TILE_N` rows each, e.g. gate
/// and up) against all `m` pre-packed AMX-BF16 activation rows `a_tiles`,
/// decoding weights once and reusing each A block across all panels in L2.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn tile_pair_bf16_stream(
    first: &Weights<'_>,
    first_from: usize,
    second: &Weights<'_>,
    second_from: usize,
    n: usize,
    a_tiles: &[u8],
    m: usize,
    mut publish: impl FnMut(usize, &[f32], &[f32]),
) {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        assert!(available(), "amx::tile_pair_bf16_stream requires AVX-512 BF16 or AMX-BF16");
        let k = first.k();
        assert!(n <= MAX_TILE_N && k == second.k() && a_tiles.len() == a_tiles_bytes(m, k));
        if n == 0 || m == 0 {
            return;
        }
        let k_tiles = k.div_ceil(A_TILE_K);
        let k_pad = k_tiles * A_TILE_K;

        SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            if n <= 8 {
                sc.prepare_paired_single_panel(first, first_from, second, second_from, n, k, k_tiles, k_pad);
                unsafe {
                    run_amx_bf16_1panel(
                        a_tiles.as_ptr(),
                        sc.b_panels[0].as_ptr().cast::<u8>(),
                        m,
                        k_tiles,
                        |m_row, rows_in_tile, c| {
                            for r in 0..rows_in_tile {
                                publish(
                                    m_row + r,
                                    &c[r * 16..r * 16 + n],
                                    &c[r * 16 + n..r * 16 + 2 * n],
                                );
                            }
                        },
                    );
                }
            } else {
                let half = n.div_ceil(16);
                let num_panels = 2 * half;
                for p in 0..half {
                    let cols = (n - p * 16).min(16);
                    sc.prepare_panel(p, first, first_from + p * 16, cols, k, k_tiles, k_pad);
                    sc.prepare_panel(half + p, second, second_from + p * 16, cols, k, k_tiles, k_pad);
                }
                let mut b_ptrs = [std::ptr::null::<u8>(); MAX_PANELS];
                for p in 0..num_panels {
                    b_ptrs[p] = sc.b_panels[p].as_ptr().cast::<u8>();
                }
                let mut row_first = [0.0f32; MAX_TILE_N];
                let mut row_second = [0.0f32; MAX_TILE_N];
                unsafe {
                    run_amx_bf16_panels(
                        a_tiles.as_ptr(),
                        &b_ptrs[..num_panels],
                        m,
                        k_tiles,
                        &mut sc.c_tiles,
                        |m_row, rows_in_tile, panel_cs| {
                            for r in 0..rows_in_tile {
                                for p in 0..half {
                                    let cols = (n - p * 16).min(16);
                                    row_first[p * 16..p * 16 + cols]
                                        .copy_from_slice(&panel_cs[p].0[r * 16..r * 16 + cols]);
                                    row_second[p * 16..p * 16 + cols]
                                        .copy_from_slice(&panel_cs[half + p].0[r * 16..r * 16 + cols]);
                                }
                                publish(m_row + r, &row_first[..n], &row_second[..n]);
                            }
                        },
                    );
                }
            }
        });
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        let _ = (first, first_from, second, second_from, n, a_tiles, m, &mut publish);
        unreachable!("amx::tile_pair_bf16_stream called without AMX-BF16");
    }
}

// ---------------------------------------------------------------------------
// Intel AMX-INT8 (`tdpbssd`) group-quantized tiled projection (K_GROUP = 512)
// ---------------------------------------------------------------------------

/// Number of `64`-element AMX-INT8 K-tiles per quantization group (`8` = `512`
/// elements per group, coalescing pairs of 256-element weight superblocks to
/// halve `tilezero`/`tilestored`/F32-scale accumulation overhead vs 256).
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
const K_GROUP_I8_TILES: usize = 8;

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
const K_GROUP_I8: usize = K_GROUP_I8_TILES * A_TILE_I8_K;

/// Weight superblock width emitted by `Weights::decode_b_panel_i8_256`.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
const K_SUBGROUP_I8: usize = 256;

/// Single-owner checked layout for AMX-INT8 packed activation tiles plus
/// trailing per-group F32 scales (`scales_off + n_groups * m * 4 <= total_bytes`).
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[derive(Clone, Copy)]
struct I8ActivationLayout {
    k_tiles: usize,
    n_groups: usize,
    scales_off: usize,
    scales_len: usize,
    total_bytes: usize,
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
impl I8ActivationLayout {
    #[inline]
    fn compute(m: usize, k: usize) -> Self {
        let m_tiles = m.div_ceil(A_TILE_ROWS);
        let k_tiles = k.div_ceil(A_TILE_I8_K);
        let tiles_bytes = m_tiles
            .checked_mul(k_tiles)
            .and_then(|t| t.checked_mul(A_TILE_BYTES))
            .expect("I8ActivationLayout tiles_bytes overflow");
        let scales_off = tiles_bytes
            .checked_add(63)
            .map(|x| x & !63)
            .expect("I8ActivationLayout scales_off overflow");
        let n_groups = k.div_ceil(K_GROUP_I8);
        let scales_len = n_groups
            .checked_mul(m)
            .expect("I8ActivationLayout scales_len overflow");
        let scales_bytes = scales_len
            .checked_mul(std::mem::size_of::<f32>())
            .expect("I8ActivationLayout scales_bytes overflow");
        let total_bytes = scales_off
            .checked_add(scales_bytes)
            .expect("I8ActivationLayout total_bytes overflow");
        Self {
            k_tiles,
            n_groups,
            scales_off,
            scales_len,
            total_bytes,
        }
    }
}

/// Validated view over packed AMX-INT8 activation tiles and aligned F32 scales.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
struct I8ActivationView<'a> {
    layout: I8ActivationLayout,
    tiles_ptr: *const u8,
    scales: &'a [f32],
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
impl<'a> I8ActivationView<'a> {
    #[inline]
    fn parse(caller: &str, a_tiles: &'a [u8], m: usize, k: usize) -> Self {
        let layout = I8ActivationLayout::compute(m, k);
        assert!(
            a_tiles.len() >= layout.total_bytes,
            "{caller} a_tiles too short: {} < {} (m={m}, k={k})",
            a_tiles.len(),
            layout.total_bytes,
        );
        let scales_ptr = unsafe { a_tiles.as_ptr().add(layout.scales_off) };
        assert!(
            (scales_ptr as usize).is_multiple_of(std::mem::align_of::<f32>()),
            "{caller} a_tiles scales pointer must be 4-byte aligned (got {scales_ptr:p})",
        );
        // SAFETY: `scales_ptr` is verified 4-byte aligned and `a_tiles` holds
        // at least `layout.scales_off + layout.scales_len * 4 <= a_tiles.len()` bytes.
        let scales = unsafe {
            std::slice::from_raw_parts(scales_ptr.cast::<f32>(), layout.scales_len)
        };
        Self {
            layout,
            tiles_ptr: a_tiles.as_ptr(),
            scales,
        }
    }
}

/// Packs one whole F32 activation row `row` (`values.len() == k`) into
/// `16 x 64` `i8` AMX A-tiles plus its per-group (`K_GROUP_I8 = 512`) F32
/// scales inside `out_base` (at least `I8ActivationLayout::compute(m, k).total_bytes`
/// writable bytes, 4-byte aligned).
///
/// # Safety
/// - `int8_available()` is true and `use_int8(m, k)` holds.
/// - `out_base` is 4-byte aligned and points to at least
///   `I8ActivationLayout::compute(m, k).total_bytes` writable bytes.
/// - No other thread concurrently writes row `row` in `out_base`.
#[inline]
pub unsafe fn pack_a_row_i8(
    values: &[f32],
    row: usize,
    m: usize,
    k: usize,
    out_base: *mut u8,
) {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        debug_assert!(values.len() == k && row < m && k >= 64);
        let layout = I8ActivationLayout::compute(m, k);
        debug_assert!(layout.total_bytes <= a_tiles_bytes(m, k));
        debug_assert!((out_base as usize).is_multiple_of(std::mem::align_of::<f32>()));
        unsafe {
            pack_a_row_i8_avx512(values, row, m, k, out_base, layout.scales_off);
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        let _ = (values, row, m, k, out_base);
        unreachable!("amx::pack_a_row_i8 called without AMX-INT8");
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn pack_a_row_i8_avx512(
    values: &[f32],
    row: usize,
    m: usize,
    k: usize,
    out_base: *mut u8,
    scales_off: usize,
) {
    use std::arch::x86_64::*;
    let k_tiles = k.div_ceil(A_TILE_I8_K);
    let n_groups = k.div_ceil(K_GROUP_I8);
    let m_tile = row / A_TILE_ROWS;
    let row_in_tile = row % A_TILE_ROWS;
    let m_tile_stride = k_tiles * A_TILE_BYTES;
    let scales_base = unsafe { out_base.add(scales_off).cast::<f32>() };
    let abs_mask = _mm512_set1_epi32(0x7fff_ffffu32 as i32);
    let vinf = _mm512_set1_ps(f32::INFINITY);

    for g in 0..n_groups {
        let g_start = g * K_GROUP_I8;
        let g_end = (g_start + K_GROUP_I8).min(k);
        let kt_start = g * K_GROUP_I8_TILES;
        let kt_end = (kt_start + K_GROUP_I8_TILES).min(k_tiles);

        let mut vmax = _mm512_setzero_ps();
        let mut nonfinite: u16 = 0;
        let mut c = g_start;
        while c + 16 <= g_end {
            let v = unsafe { _mm512_loadu_ps(values.as_ptr().add(c)) };
            let av = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), abs_mask));
            nonfinite |= _mm512_cmp_ps_mask::<_CMP_NLT_UQ>(av, vinf);
            vmax = _mm512_max_ps(vmax, av);
            c += 16;
        }
        let mut amax = _mm512_reduce_max_ps(vmax);
        let mut has_nonfinite = nonfinite != 0;
        while c < g_end {
            let v = values[c];
            if !v.is_finite() {
                has_nonfinite = true;
            }
            amax = amax.max(v.abs());
            c += 1;
        }

        let scale_ptr = unsafe { scales_base.add(g * m + row) };
        if has_nonfinite || amax == 0.0 {
            // Nonfinite groups write `f32::NAN` to `a_scales[g * m + row]` so
            // `tile_i8_stream` / `tile_pair_i8_stream` route that row through
            // exact IEEE-754 F32 dot from the original activations and decoded
            // weights (preserving `+Inf + (-Inf) = NaN`, `Inf * 0 = NaN`, and
            // exact `±Inf` signs with zero fast-path overhead).
            unsafe { scale_ptr.write(if has_nonfinite { f32::NAN } else { 0.0 }) };
            for kt in kt_start..kt_end {
                let dst = unsafe {
                    out_base.add(m_tile * m_tile_stride + kt * A_TILE_BYTES + row_in_tile * 64)
                };
                unsafe { std::ptr::write_bytes(dst, 0, 64) };
            }
            continue;
        }

        let scale = amax / 127.0;
        let inv = 127.0 / amax;
        unsafe { scale_ptr.write(scale) };
        let vinv = _mm512_set1_ps(inv);
        for kt in kt_start..kt_end {
            let k_base = kt * 64;
            let dst = unsafe {
                out_base.add(m_tile * m_tile_stride + kt * A_TILE_BYTES + row_in_tile * 64)
            };
            if k_base + 64 <= k {
                for off in (0..64).step_by(16) {
                    let v = unsafe { _mm512_loadu_ps(values.as_ptr().add(k_base + off)) };
                    let vi = _mm512_cvtps_epi32(_mm512_mul_ps(v, vinv));
                    let vb = _mm512_cvtsepi32_epi8(vi);
                    unsafe { _mm_storeu_si128(dst.add(off).cast::<__m128i>(), vb) };
                }
            } else {
                let mut tile_row = [0i8; 64];
                let rem = k - k_base;
                for off in 0..rem {
                    tile_row[off] = (values[k_base + off] * inv)
                        .round_ties_even()
                        .clamp(-127.0, 127.0) as i8;
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(tile_row.as_ptr().cast::<u8>(), dst, 64);
                }
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct AlignedI32<const N: usize>([i32; N]);

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn rescale_b_panel_rows_avx512(
    rows: &mut [[u32; 16]],
    ratios: &[f32; 16],
    expand4: std::arch::x86_64::__m512i,
) {
    use std::arch::x86_64::*;
    let vr0 = _mm512_permutexvar_ps(expand4, _mm512_castps128_ps512(unsafe { _mm_loadu_ps(ratios.as_ptr()) }));
    let vr1 = _mm512_permutexvar_ps(expand4, _mm512_castps128_ps512(unsafe { _mm_loadu_ps(ratios.as_ptr().add(4)) }));
    let vr2 = _mm512_permutexvar_ps(expand4, _mm512_castps128_ps512(unsafe { _mm_loadu_ps(ratios.as_ptr().add(8)) }));
    let vr3 = _mm512_permutexvar_ps(expand4, _mm512_castps128_ps512(unsafe { _mm_loadu_ps(ratios.as_ptr().add(12)) }));
    for row in rows.iter_mut() {
        let ptr = row.as_mut_ptr().cast::<u8>();
        let q0 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(
            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(unsafe { _mm_loadu_si128(ptr.cast::<__m128i>()) })),
            vr0,
        )));
        let q1 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(
            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(unsafe { _mm_loadu_si128(ptr.add(16).cast::<__m128i>()) })),
            vr1,
        )));
        let q2 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(
            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(unsafe { _mm_loadu_si128(ptr.add(32).cast::<__m128i>()) })),
            vr2,
        )));
        let q3 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(
            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(unsafe { _mm_loadu_si128(ptr.add(48).cast::<__m128i>()) })),
            vr3,
        )));
        unsafe {
            _mm_storeu_si128(ptr.cast::<__m128i>(), q0);
            _mm_storeu_si128(ptr.add(16).cast::<__m128i>(), q1);
            _mm_storeu_si128(ptr.add(32).cast::<__m128i>(), q2);
            _mm_storeu_si128(ptr.add(48).cast::<__m128i>(), q3);
        }
    }
}

/// Coalesces pairs of 256-element B-panel groups into 512-element groups in
/// place, rescaling each column's smaller-scale half to the pair's shared
/// maximum scale (`s_new[c] = max(s0[c], s1[c])`). Trailing unpaired 256-groups
/// are carried through unchanged.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn coalesce_b_panel_i8_pairs_avx512(
    b_panel: &mut [[u32; 16]],
    scales_256: &[[f32; 16]],
    scales_512: &mut [[f32; 16]],
) {
    use std::arch::x86_64::_mm512_set_epi32;
    let n_groups_256 = scales_256.len();
    let n_groups_512 = scales_512.len();
    debug_assert_eq!(n_groups_512, n_groups_256.div_ceil(2));
    let dwords_len = b_panel.len();
    let expand4 = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);

    for g in 0..n_groups_512 {
        let g0 = 2 * g;
        let g1 = g0 + 1;
        if g1 >= n_groups_256 {
            scales_512[g] = scales_256[g0];
            continue;
        }
        let s0 = scales_256[g0];
        let s1 = scales_256[g1];
        let mut s_new = [0.0f32; 16];
        let mut r0 = [1.0f32; 16];
        let mut r1 = [1.0f32; 16];
        let mut rescale0 = false;
        let mut rescale1 = false;
        for c in 0..16 {
            let a = s0[c];
            let b = s1[c];
            if !a.is_finite() || !b.is_finite() {
                s_new[c] = f32::NAN;
                r0[c] = 0.0;
                r1[c] = 0.0;
                rescale0 = true;
                rescale1 = true;
            } else {
                let m = a.max(b);
                s_new[c] = m;
                if m == 0.0 {
                    r0[c] = 0.0;
                    r1[c] = 0.0;
                } else {
                    if a < m {
                        r0[c] = a / m;
                        rescale0 = true;
                    }
                    if b < m {
                        r1[c] = b / m;
                        rescale1 = true;
                    }
                }
            }
        }
        scales_512[g] = s_new;
        if rescale0 {
            let start0 = g0 * 64;
            let end0 = (start0 + 64).min(dwords_len);
            unsafe { rescale_b_panel_rows_avx512(&mut b_panel[start0..end0], &r0, expand4) };
        }
        if rescale1 {
            let start1 = g1 * 64;
            let end1 = (start1 + 64).min(dwords_len);
            unsafe { rescale_b_panel_rows_avx512(&mut b_panel[start1..end1], &r1, expand4) };
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
struct AmxInt8Scratch {
    b_panels: [Vec<BTileRow>; MAX_PANELS],
    /// Per-group weight scales: `b_scales[panel_idx][g]` holds 16 column scales.
    b_scales: [Vec<[f32; 16]>; MAX_PANELS],
    /// Temporary 256-element subgroup scales decoded before pairwise coalescing to 512.
    b_scales_256: Vec<[f32; 16]>,
    c_tiles: Vec<AlignedF32<256>>,
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
impl AmxInt8Scratch {
    fn new() -> Self {
        Self {
            b_panels: std::array::from_fn(|_| Vec::new()),
            b_scales: std::array::from_fn(|_| Vec::new()),
            b_scales_256: Vec::new(),
            c_tiles: Vec::new(),
        }
    }

    #[inline]
    fn prepare_panel_i8(
        &mut self,
        panel_idx: usize,
        weights: &Weights<'_>,
        first: usize,
        cols: usize,
        k: usize,
        k_tiles: usize,
    ) {
        debug_assert!(cols <= 16);
        let dwords_len = k_tiles * 16;
        let n_groups_256 = k.div_ceil(K_SUBGROUP_I8);
        let n_groups = k.div_ceil(K_GROUP_I8);
        let panel = &mut self.b_panels[panel_idx];
        if panel.len() < dwords_len {
            panel.resize(dwords_len, BTileRow([0u32; 16]));
        }
        if self.b_scales_256.len() < n_groups_256 {
            self.b_scales_256.resize(n_groups_256, [0.0; 16]);
        }
        let scales = &mut self.b_scales[panel_idx];
        if scales.len() < n_groups {
            scales.resize(n_groups, [0.0; 16]);
        }
        const { assert!(std::mem::size_of::<BTileRow>() == std::mem::size_of::<[u32; 16]>()) };
        let b_panel = unsafe {
            std::slice::from_raw_parts_mut(panel.as_mut_ptr().cast::<[u32; 16]>(), dwords_len)
        };
        weights.decode_b_panel_i8_256(first, cols, b_panel, &mut self.b_scales_256[..n_groups_256]);
        unsafe {
            coalesce_b_panel_i8_pairs_avx512(
                b_panel,
                &self.b_scales_256[..n_groups_256],
                &mut scales[..n_groups],
            );
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
thread_local! {
    static SCRATCH_I8: RefCell<AmxInt8Scratch> = RefCell::new(AmxInt8Scratch::new());
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn accum_tile_i32_to_f32(
    c_i32: &AlignedI32<256>,
    c_f32: &mut AlignedF32<256>,
    a_scales: &[f32],
    b_scale: &[f32; 16],
    first_group: bool,
) {
    use std::arch::x86_64::*;
    let vbs = unsafe { _mm512_loadu_ps(b_scale.as_ptr()) };
    let rows = a_scales.len();
    if first_group {
        for r in 0..rows {
            let vas = _mm512_set1_ps(a_scales[r]);
            let vc = unsafe { _mm512_load_si512(c_i32.0.as_ptr().add(r * 16).cast::<__m512i>()) };
            let out = _mm512_mul_ps(_mm512_cvtepi32_ps(vc), _mm512_mul_ps(vas, vbs));
            unsafe { _mm512_store_ps(c_f32.0.as_mut_ptr().add(r * 16), out) };
        }
    } else {
        for r in 0..rows {
            let vas = _mm512_set1_ps(a_scales[r]);
            let vc = unsafe { _mm512_load_si512(c_i32.0.as_ptr().add(r * 16).cast::<__m512i>()) };
            let prev = unsafe { _mm512_load_ps(c_f32.0.as_ptr().add(r * 16)) };
            let out = _mm512_fmadd_ps(_mm512_cvtepi32_ps(vc), _mm512_mul_ps(vas, vbs), prev);
            unsafe { _mm512_store_ps(c_f32.0.as_mut_ptr().add(r * 16), out) };
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn accum_tile_pair_i32_to_f32(
    c0_i32: &AlignedI32<256>,
    c1_i32: &AlignedI32<256>,
    c0_f32: &mut AlignedF32<256>,
    c1_f32: &mut AlignedF32<256>,
    a_scales: &[f32],
    vbs0: std::arch::x86_64::__m512,
    vbs1: std::arch::x86_64::__m512,
    first_group: bool,
) {
    use std::arch::x86_64::*;
    let rows = a_scales.len();
    let p0_i = c0_i32.0.as_ptr();
    let p1_i = c1_i32.0.as_ptr();
    let p0_f = c0_f32.0.as_mut_ptr();
    let p1_f = c1_f32.0.as_mut_ptr();
    if first_group {
        for r in 0..rows {
            let off = r * 16;
            let vas = _mm512_set1_ps(unsafe { *a_scales.get_unchecked(r) });
            let vc0 = _mm512_cvtepi32_ps(unsafe { _mm512_load_si512(p0_i.add(off).cast::<__m512i>()) });
            let vc1 = _mm512_cvtepi32_ps(unsafe { _mm512_load_si512(p1_i.add(off).cast::<__m512i>()) });
            let out0 = _mm512_mul_ps(vc0, _mm512_mul_ps(vas, vbs0));
            let out1 = _mm512_mul_ps(vc1, _mm512_mul_ps(vas, vbs1));
            unsafe {
                _mm512_store_ps(p0_f.add(off), out0);
                _mm512_store_ps(p1_f.add(off), out1);
            }
        }
    } else {
        for r in 0..rows {
            let off = r * 16;
            let vas = _mm512_set1_ps(unsafe { *a_scales.get_unchecked(r) });
            let vc0 = _mm512_cvtepi32_ps(unsafe { _mm512_load_si512(p0_i.add(off).cast::<__m512i>()) });
            let vc1 = _mm512_cvtepi32_ps(unsafe { _mm512_load_si512(p1_i.add(off).cast::<__m512i>()) });
            let prev0 = unsafe { _mm512_load_ps(p0_f.add(off)) };
            let prev1 = unsafe { _mm512_load_ps(p1_f.add(off)) };
            let out0 = _mm512_fmadd_ps(vc0, _mm512_mul_ps(vas, vbs0), prev0);
            let out1 = _mm512_fmadd_ps(vc1, _mm512_mul_ps(vas, vbs1), prev1);
            unsafe {
                _mm512_store_ps(p0_f.add(off), out0);
                _mm512_store_ps(p1_f.add(off), out1);
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,avx512bw")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_amx_i8_panels(
    a_tiles: *const u8,
    a_scales: &[f32],
    b_ptrs: &[*const u8],
    b_scales: &[Vec<[f32; 16]>],
    m: usize,
    k_tiles: usize,
    n_groups: usize,
    c_tiles: &mut Vec<AlignedF32<256>>,
    mut write_tile: impl FnMut(usize, usize, &[AlignedF32<256>]),
) {
    use std::arch::x86_64::_mm512_loadu_ps;

    let num_panels = b_ptrs.len();
    debug_assert!((1..=MAX_PANELS).contains(&num_panels));
    let m_tile_stride = k_tiles * A_TILE_BYTES;
    let total_m_tiles = m.div_ceil(16);
    let max_m_tiles = total_m_tiles.min(M_BLK_TILES);
    let needed = max_m_tiles * num_panels;
    if c_tiles.len() < needed {
        c_tiles.resize(needed, AlignedF32([0.0f32; 256]));
    }

    let _tile_guard = unsafe { configure_tiles() };
    let stride64: usize = 64;
    let mut t00 = AlignedI32([0i32; 256]);
    let mut t01 = AlignedI32([0i32; 256]);
    let mut t10 = AlignedI32([0i32; 256]);
    let mut t11 = AlignedI32([0i32; 256]);

    // Loop order: `m_block` (up to 32 M-tiles = 512 rows) -> `g` (K-group = 512)
    // -> `p` (B-panel pair) -> `mt` (inner M-tile pairs).
    // Keeps each `(p, p+1, g)` B-panel pair (16 KB) 100% resident in 48 KB L1D
    // across all 16 M-tile pairs, `a_tiles[m_block, g]` (<= 256 KB) resident in
    // 2 MB L2 across all B-panels, and `c_tiles` (<= 512 KB) resident in L2,
    // while preserving exact K-group accumulation order (`g = 0..n_groups`).
    let mut m_start = 0usize;
    let mut m_tile_base = 0usize;
    while m_start < m {
        let m_block_rows = (m - m_start).min(M_BLK_TILES * 16);
        let m_block_tiles = m_block_rows.div_ceil(16);
        let c_block = &mut c_tiles[..m_block_tiles * num_panels];

        if k_tiles == 0 {
            for tile in c_block.iter_mut() {
                tile.0.fill(0.0);
            }
        } else {
            for g in 0..n_groups {
                let first_group = g == 0;
                let kt_start = g * K_GROUP_I8_TILES;
                let kt_len = (k_tiles - kt_start).min(K_GROUP_I8_TILES);
                let k_byte_off = kt_start * A_TILE_BYTES;
                let a_sc_g = &a_scales[g * m..(g + 1) * m];

                let mut p = 0usize;
                while p + 1 < num_panels {
                    let b0_base = unsafe { b_ptrs[p].add(k_byte_off) };
                    let b1_base = unsafe { b_ptrs[p + 1].add(k_byte_off) };
                    let vbs0 = unsafe { _mm512_loadu_ps(b_scales[p][g].as_ptr()) };
                    let vbs1 = unsafe { _mm512_loadu_ps(b_scales[p + 1][g].as_ptr()) };

                    let mut mt = 0usize;
                    while mt < m_block_tiles {
                        let row0_idx = m_start + mt * 16;
                        let rows0 = (m - row0_idx).min(16);
                        let has_second = mt + 1 < m_block_tiles;
                        let a0_base = unsafe { a_tiles.add((m_tile_base + mt) * m_tile_stride + k_byte_off) };

                        if has_second {
                            let row1_idx = row0_idx + 16;
                            let rows1 = (m - row1_idx).min(16);
                            let a1_base = unsafe { a0_base.add(m_tile_stride) };
                            let (mut pa0, mut pa1, mut pb0, mut pb1, mut cnt) =
                                (a0_base, a1_base, b0_base, b1_base, kt_len);
                            unsafe {
                                std::arch::asm!(
                                    "tilezero tmm0",
                                    "tilezero tmm1",
                                    "tilezero tmm2",
                                    "tilezero tmm3",
                                    "2:",
                                    "tileloadd tmm4, [{a0} + {st}*1]",
                                    "tileloadd tmm6, [{b0} + {st}*1]",
                                    "tdpbssd tmm0, tmm4, tmm6",
                                    "tileloadd tmm7, [{b1} + {st}*1]",
                                    "tdpbssd tmm1, tmm4, tmm7",
                                    "tileloadd tmm5, [{a1} + {st}*1]",
                                    "tdpbssd tmm2, tmm5, tmm6",
                                    "tdpbssd tmm3, tmm5, tmm7",
                                    "add {a0}, 1024",
                                    "add {a1}, 1024",
                                    "add {b0}, 1024",
                                    "add {b1}, 1024",
                                    "dec {cnt}",
                                    "jnz 2b",
                                    "tilestored [{c00} + {st}*1], tmm0",
                                    "tilestored [{c01} + {st}*1], tmm1",
                                    "tilestored [{c10} + {st}*1], tmm2",
                                    "tilestored [{c11} + {st}*1], tmm3",
                                    a0 = inout(reg) pa0,
                                    a1 = inout(reg) pa1,
                                    b0 = inout(reg) pb0,
                                    b1 = inout(reg) pb1,
                                    cnt = inout(reg) cnt,
                                    c00 = in(reg) t00.0.as_mut_ptr(),
                                    c01 = in(reg) t01.0.as_mut_ptr(),
                                    c10 = in(reg) t10.0.as_mut_ptr(),
                                    c11 = in(reg) t11.0.as_mut_ptr(),
                                    st = in(reg) stride64,
                                    options(nostack),
                                );
                            }
                            let _ = (pa0, pa1, pb0, pb1, cnt);
                            let (c_row0, c_row1) =
                                c_block[mt * num_panels..(mt + 2) * num_panels].split_at_mut(num_panels);
                            let (lo0, hi0) = c_row0.split_at_mut(p + 1);
                            let (lo1, hi1) = c_row1.split_at_mut(p + 1);
                            unsafe {
                                accum_tile_pair_i32_to_f32(
                                    &t00,
                                    &t01,
                                    &mut lo0[p],
                                    &mut hi0[0],
                                    &a_sc_g[row0_idx..row0_idx + rows0],
                                    vbs0,
                                    vbs1,
                                    first_group,
                                );
                                accum_tile_pair_i32_to_f32(
                                    &t10,
                                    &t11,
                                    &mut lo1[p],
                                    &mut hi1[0],
                                    &a_sc_g[row1_idx..row1_idx + rows1],
                                    vbs0,
                                    vbs1,
                                    first_group,
                                );
                            }
                            mt += 2;
                        } else {
                            let (mut pa0, mut pb0, mut pb1, mut cnt) = (a0_base, b0_base, b1_base, kt_len);
                            unsafe {
                                std::arch::asm!(
                                    "tilezero tmm0",
                                    "tilezero tmm1",
                                    "2:",
                                    "tileloadd tmm4, [{a0} + {st}*1]",
                                    "tileloadd tmm6, [{b0} + {st}*1]",
                                    "tdpbssd tmm0, tmm4, tmm6",
                                    "tileloadd tmm7, [{b1} + {st}*1]",
                                    "tdpbssd tmm1, tmm4, tmm7",
                                    "add {a0}, 1024",
                                    "add {b0}, 1024",
                                    "add {b1}, 1024",
                                    "dec {cnt}",
                                    "jnz 2b",
                                    "tilestored [{c00} + {st}*1], tmm0",
                                    "tilestored [{c01} + {st}*1], tmm1",
                                    a0 = inout(reg) pa0,
                                    b0 = inout(reg) pb0,
                                    b1 = inout(reg) pb1,
                                    cnt = inout(reg) cnt,
                                    c00 = in(reg) t00.0.as_mut_ptr(),
                                    c01 = in(reg) t01.0.as_mut_ptr(),
                                    st = in(reg) stride64,
                                    options(nostack),
                                );
                            }
                            let _ = (pa0, pb0, pb1, cnt);
                            let c_row0 = &mut c_block[mt * num_panels..(mt + 1) * num_panels];
                            let (lo0, hi0) = c_row0.split_at_mut(p + 1);
                            unsafe {
                                accum_tile_pair_i32_to_f32(
                                    &t00,
                                    &t01,
                                    &mut lo0[p],
                                    &mut hi0[0],
                                    &a_sc_g[row0_idx..row0_idx + rows0],
                                    vbs0,
                                    vbs1,
                                    first_group,
                                );
                            }
                            mt += 1;
                        }
                    }
                    p += 2;
                }

                if p < num_panels {
                    let b0_base = unsafe { b_ptrs[p].add(k_byte_off) };
                    let bs0 = &b_scales[p][g];
                    let mut mt = 0usize;
                    while mt < m_block_tiles {
                        let row0_idx = m_start + mt * 16;
                        let rows0 = (m - row0_idx).min(16);
                        let has_second = mt + 1 < m_block_tiles;
                        let a0_base = unsafe { a_tiles.add((m_tile_base + mt) * m_tile_stride + k_byte_off) };
                        if has_second {
                            let row1_idx = row0_idx + 16;
                            let rows1 = (m - row1_idx).min(16);
                            let a1_base = unsafe { a0_base.add(m_tile_stride) };
                            let (mut pa0, mut pa1, mut pb0, mut cnt) = (a0_base, a1_base, b0_base, kt_len);
                            unsafe {
                                std::arch::asm!(
                                    "tilezero tmm0",
                                    "tilezero tmm2",
                                    "2:",
                                    "tileloadd tmm4, [{a0} + {st}*1]",
                                    "tileloadd tmm6, [{b0} + {st}*1]",
                                    "tdpbssd tmm0, tmm4, tmm6",
                                    "tileloadd tmm5, [{a1} + {st}*1]",
                                    "tdpbssd tmm2, tmm5, tmm6",
                                    "add {a0}, 1024",
                                    "add {a1}, 1024",
                                    "add {b0}, 1024",
                                    "dec {cnt}",
                                    "jnz 2b",
                                    "tilestored [{c00} + {st}*1], tmm0",
                                    "tilestored [{c10} + {st}*1], tmm2",
                                    a0 = inout(reg) pa0,
                                    a1 = inout(reg) pa1,
                                    b0 = inout(reg) pb0,
                                    cnt = inout(reg) cnt,
                                    c00 = in(reg) t00.0.as_mut_ptr(),
                                    c10 = in(reg) t10.0.as_mut_ptr(),
                                    st = in(reg) stride64,
                                    options(nostack),
                                );
                            }
                            let _ = (pa0, pa1, pb0, cnt);
                            let (c_row0, c_row1) =
                                c_block[mt * num_panels..(mt + 2) * num_panels].split_at_mut(num_panels);
                            unsafe {
                                accum_tile_i32_to_f32(&t00, &mut c_row0[p], &a_sc_g[row0_idx..row0_idx + rows0], bs0, first_group);
                                accum_tile_i32_to_f32(&t10, &mut c_row1[p], &a_sc_g[row1_idx..row1_idx + rows1], bs0, first_group);
                            }
                            mt += 2;
                        } else {
                            let (mut pa0, mut pb0, mut cnt) = (a0_base, b0_base, kt_len);
                            unsafe {
                                std::arch::asm!(
                                    "tilezero tmm0",
                                    "2:",
                                    "tileloadd tmm4, [{a0} + {st}*1]",
                                    "tileloadd tmm6, [{b0} + {st}*1]",
                                    "tdpbssd tmm0, tmm4, tmm6",
                                    "add {a0}, 1024",
                                    "add {b0}, 1024",
                                    "dec {cnt}",
                                    "jnz 2b",
                                    "tilestored [{c00} + {st}*1], tmm0",
                                    a0 = inout(reg) pa0,
                                    b0 = inout(reg) pb0,
                                    cnt = inout(reg) cnt,
                                    c00 = in(reg) t00.0.as_mut_ptr(),
                                    st = in(reg) stride64,
                                    options(nostack),
                                );
                            }
                            let _ = (pa0, pb0, cnt);
                            unsafe {
                                accum_tile_i32_to_f32(
                                    &t00,
                                    &mut c_block[mt * num_panels + p],
                                    &a_sc_g[row0_idx..row0_idx + rows0],
                                    bs0,
                                    first_group,
                                );
                            }
                            mt += 1;
                        }
                    }
                }
            }
        }

        for mt in 0..m_block_tiles {
            let m_row = m_start + mt * 16;
            let rows_in_tile = (m - m_row).min(16);
            write_tile(m_row, rows_in_tile, &c_block[mt * num_panels..(mt + 1) * num_panels]);
        }
        m_start += m_block_rows;
        m_tile_base += m_block_tiles;
    }

    drop(_tile_guard);
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[inline]
fn exact_exceptional_dot_row(
    weights: &Weights<'_>,
    from: usize,
    n: usize,
    a_row: &[f32],
    w_buf: &mut Vec<f32>,
    out: &mut [f32],
) {
    let k = a_row.len();
    if w_buf.len() < k {
        w_buf.resize(k, 0.0);
    }
    let w_slice = &mut w_buf[..k];
    for col in 0..n {
        weights.decode_row(from + col, w_slice);
        let mut acc = 0.0f32;
        for (&a, &w) in a_row.iter().zip(w_slice.iter()) {
            acc += a * w;
        }
        out[col] = acc;
    }
}

/// Streaming Intel AMX-INT8 (`tdpbssd`) group-quantized (`K_GROUP = 512`)
/// projection of `n` (`<= MAX_TILE_N`) weight rows from `from` against `m`
/// activation rows packed by [`pack_a_row_i8`] (with original F32 rows `a_f32`
/// used only for rare nonfinite rows so IEEE-754 `±Inf`/`NaN` semantics are
/// exact), calling `publish(row, &proj[..n])`.
#[inline]
pub fn tile_i8_stream(
    weights: &Weights<'_>,
    from: usize,
    n: usize,
    a_f32: &[f32],
    a_tiles: &[u8],
    m: usize,
    mut publish: impl FnMut(usize, &[f32]),
) {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        assert!(int8_available(), "amx::tile_i8_stream requires AMX-INT8");
        if m == 0 || n == 0 {
            return;
        }
        assert!(n <= MAX_TILE_N, "tile_i8_stream n ({n}) exceeds MAX_TILE_N ({MAX_TILE_N})");
        let k = weights.k();
        assert_eq!(a_f32.len(), m * k, "tile_i8_stream a_f32 length mismatch");
        let a_view = I8ActivationView::parse("tile_i8_stream", a_tiles, m, k);
        let (k_tiles, n_groups) = (a_view.layout.k_tiles, a_view.layout.n_groups);
        let num_panels = n.div_ceil(16);
        let a_scales = a_view.scales;
        let any_nonfinite = a_scales.iter().any(|s| !s.is_finite());

        SCRATCH_I8.with(|cell| {
            let mut sc_guard = cell.borrow_mut();
            let sc = &mut *sc_guard;
            for p in 0..num_panels {
                let cols = (n - p * 16).min(16);
                sc.prepare_panel_i8(p, weights, from + p * 16, cols, k, k_tiles);
            }
            let mut b_ptrs = [std::ptr::null::<u8>(); MAX_PANELS];
            for p in 0..num_panels {
                b_ptrs[p] = sc.b_panels[p].as_ptr().cast::<u8>();
            }
            let mut row_buf = [0.0f32; MAX_TILE_N];
            let mut exc_w = Vec::new();
            unsafe {
                run_amx_i8_panels(
                    a_view.tiles_ptr,
                    a_scales,
                    &b_ptrs[..num_panels],
                    &sc.b_scales[..num_panels],
                    m,
                    k_tiles,
                    n_groups,
                    &mut sc.c_tiles,
                    |m_row, rows_in_tile, panel_cs| {
                        for r in 0..rows_in_tile {
                            let row = m_row + r;
                            if any_nonfinite
                                && (0..n_groups).any(|g| !a_scales[g * m + row].is_finite())
                            {
                                exact_exceptional_dot_row(
                                    weights,
                                    from,
                                    n,
                                    &a_f32[row * k..(row + 1) * k],
                                    &mut exc_w,
                                    &mut row_buf[..n],
                                );
                            } else {
                                for (p, c_panel) in panel_cs.iter().enumerate() {
                                    let cols = (n - p * 16).min(16);
                                    row_buf[p * 16..p * 16 + cols]
                                        .copy_from_slice(&c_panel.0[r * 16..r * 16 + cols]);
                                }
                            }
                            publish(row, &row_buf[..n]);
                        }
                    },
                );
            }
        });
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        let _ = (weights, from, n, a_f32, a_tiles, m, &mut publish);
        unreachable!("amx::tile_i8_stream called without AMX-INT8");
    }
}

/// Streaming paired Intel AMX-INT8 (`tdpbssd`) group-quantized (`K_GROUP = 512`)
/// projection of two matrices (`first`, `second`, `n <= MAX_TILE_N` rows each)
/// sharing `a_tiles` (`pack_a_row_i8`, with original F32 rows `a_f32` used only
/// for rare nonfinite rows), calling `publish(row, &a[..n], &b[..n])`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn tile_pair_i8_stream(
    first: &Weights<'_>,
    first_from: usize,
    second: &Weights<'_>,
    second_from: usize,
    n: usize,
    a_f32: &[f32],
    a_tiles: &[u8],
    m: usize,
    mut publish: impl FnMut(usize, &[f32], &[f32]),
) {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        assert!(int8_available(), "amx::tile_pair_i8_stream requires AMX-INT8");
        if m == 0 || n == 0 {
            return;
        }
        assert!(n <= MAX_TILE_N, "tile_pair_i8_stream n ({n}) exceeds MAX_TILE_N ({MAX_TILE_N})");
        let k = first.k();
        assert_eq!(second.k(), k, "paired weights must have matching K");
        assert_eq!(a_f32.len(), m * k, "tile_pair_i8_stream a_f32 length mismatch");
        let a_view = I8ActivationView::parse("tile_pair_i8_stream", a_tiles, m, k);
        let (k_tiles, n_groups) = (a_view.layout.k_tiles, a_view.layout.n_groups);
        let half = n.div_ceil(16);
        let num_panels = 2 * half;
        let a_scales = a_view.scales;
        let any_nonfinite = a_scales.iter().any(|s| !s.is_finite());

        SCRATCH_I8.with(|cell| {
            let mut sc_guard = cell.borrow_mut();
            let sc = &mut *sc_guard;
            for p in 0..half {
                let cols = (n - p * 16).min(16);
                sc.prepare_panel_i8(p, first, first_from + p * 16, cols, k, k_tiles);
                sc.prepare_panel_i8(half + p, second, second_from + p * 16, cols, k, k_tiles);
            }
            let mut b_ptrs = [std::ptr::null::<u8>(); MAX_PANELS];
            for p in 0..num_panels {
                b_ptrs[p] = sc.b_panels[p].as_ptr().cast::<u8>();
            }
            let mut row_first = [0.0f32; MAX_TILE_N];
            let mut row_second = [0.0f32; MAX_TILE_N];
            let mut exc_w = Vec::new();
            unsafe {
                run_amx_i8_panels(
                    a_view.tiles_ptr,
                    a_scales,
                    &b_ptrs[..num_panels],
                    &sc.b_scales[..num_panels],
                    m,
                    k_tiles,
                    n_groups,
                    &mut sc.c_tiles,
                    |m_row, rows_in_tile, panel_cs| {
                        for r in 0..rows_in_tile {
                            let row = m_row + r;
                            if any_nonfinite
                                && (0..n_groups).any(|g| !a_scales[g * m + row].is_finite())
                            {
                                let a_row = &a_f32[row * k..(row + 1) * k];
                                exact_exceptional_dot_row(
                                    first,
                                    first_from,
                                    n,
                                    a_row,
                                    &mut exc_w,
                                    &mut row_first[..n],
                                );
                                exact_exceptional_dot_row(
                                    second,
                                    second_from,
                                    n,
                                    a_row,
                                    &mut exc_w,
                                    &mut row_second[..n],
                                );
                            } else {
                                for p in 0..half {
                                    let cols = (n - p * 16).min(16);
                                    row_first[p * 16..p * 16 + cols]
                                        .copy_from_slice(&panel_cs[p].0[r * 16..r * 16 + cols]);
                                    row_second[p * 16..p * 16 + cols]
                                        .copy_from_slice(&panel_cs[half + p].0[r * 16..r * 16 + cols]);
                                }
                            }
                            publish(row, &row_first[..n], &row_second[..n]);
                        }
                    },
                );
            }
        });
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        let _ = (first, first_from, second, second_from, n, a_f32, a_tiles, m, &mut publish);
        unreachable!("amx::tile_pair_i8_stream called without AMX-INT8");
    }
}

#[inline(always)]
fn check_f32_matrix(name: &str, slice: &[f32], rows: usize, width: usize, stride: usize) {
    assert!(stride >= width, "{name} stride ({stride}) smaller than width ({width})");
    if rows == 0 || width == 0 {
        return;
    }
    let required = (rows - 1)
        .checked_mul(stride)
        .and_then(|off| off.checked_add(width))
        .unwrap_or_else(|| panic!("{name} matrix extent overflow"));
    assert!(
        slice.len() >= required,
        "{name} slice too short: len {} < required {required}",
        slice.len()
    );
}

/// Fast single-pass AVX-512 packing of row-major F32 `a[m, k]` (stride `lda`)
/// into contiguous `16 x 32` BF16 AMX A-tiles (`out`), keeping the outer `row`
/// and `kp` loops inside the `#[target_feature]` boundary.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
unsafe fn pack_a_f32_matrix_avx512(a: *const f32, m: usize, k: usize, lda: usize, out: *mut u8) {
    let k_tiles = k.div_ceil(A_TILE_K);
    for row in 0..m {
        let m_tile = row / A_TILE_ROWS;
        let m_sub = row % A_TILE_ROWS;
        let tile_row_base = unsafe { out.add(m_tile * k_tiles * A_TILE_BYTES) };
        let is_tail_pad = row + 1 == m && m_sub + 1 < A_TILE_ROWS;
        let src_row = unsafe { a.add(row * lda) };
        for kp in 0..k_tiles {
            let off = kp * A_TILE_K;
            let chunk_len = (k - off).min(A_TILE_K);
            let dst_tile = unsafe { tile_row_base.add(kp * A_TILE_BYTES) };
            let dst_row = unsafe { dst_tile.add(m_sub * 64).cast::<u16>() };
            if chunk_len == 32 {
                unsafe {
                    std::arch::asm!(
                        "vmovups zmm0, [{s}]",
                        "vmovups zmm1, [{s} + 64]",
                        "vcvtne2ps2bf16 zmm0, zmm1, zmm0",
                        "vmovdqu16 [{d}], zmm0",
                        s = in(reg) src_row.add(off),
                        d = in(reg) dst_row,
                        out("zmm0") _,
                        out("zmm1") _,
                        options(nostack),
                    );
                }
            } else {
                let mut i = 0usize;
                while i < chunk_len {
                    unsafe { *dst_row.add(i) = f32_to_bf16_rne(*src_row.add(off + i)) };
                    i += 1;
                }
                while i < A_TILE_K {
                    unsafe { *dst_row.add(i) = 0 };
                    i += 1;
                }
            }
            if is_tail_pad {
                let pad_start = (m_sub + 1) * 64;
                unsafe {
                    std::ptr::write_bytes(dst_tile.add(pad_start), 0, A_TILE_BYTES - pad_start);
                }
            }
        }
    }
}

/// Packs an F32 matrix `a` (`m x k`, row stride `lda >= k`) into pre-packed
/// `16 x 32` BF16 A-tiles in `out`, resizing `out` to `a_tiles_bytes(m, k)`.
#[inline]
pub fn pack_a_f32_matrix(a: &[f32], m: usize, k: usize, lda: usize, out: &mut Vec<u8>) {
    assert!(available(), "amx::pack_a_f32_matrix requires AMX-BF16");
    check_f32_matrix("pack_a_f32_matrix A", a, m, k, lda);
    if m == 0 || k == 0 {
        return;
    }
    let needed = a_tiles_bytes(m, k);
    if out.len() < needed {
        out.resize(needed, 0);
    }
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        // SAFETY: `available()` checked above, `out` has `a_tiles_bytes(m, k)` bytes.
        unsafe {
            pack_a_f32_matrix_avx512(a.as_ptr(), m, k, lda, out.as_mut_ptr());
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        let _ = (a, m, k, lda, out);
        unreachable!("amx::pack_a_f32_matrix requires AMX-BF16");
    }
}

/// Packs one 16-column strip `col_base..col_base+cols` (`cols <= 16`) of a
/// row-major F32 matrix `b` (`k x n`, stride `ldb`) directly into VNNI BF16
/// `BTileRow`s (`k_tiles * 16` rows) without a 16x16 transpose.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,avx512bw,avx512bf16,avx2")]
unsafe fn pack_b_rowmajor_panel_avx512(
    b: *const f32,
    k: usize,
    ldb: usize,
    col_base: usize,
    cols: usize,
    k_tiles: usize,
    panel: *mut BTileRow,
) {
    use std::arch::x86_64::*;
    let total_pairs = k_tiles * 16;
    if cols == 16 {
        let full_pairs = k / 2;
        for pair in 0..full_pairs {
            unsafe {
                let r0 = _mm512_loadu_ps(b.add((2 * pair) * ldb + col_base));
                let r1 = _mm512_loadu_ps(b.add((2 * pair + 1) * ldb + col_base));
                let b0: __m256i = std::mem::transmute(_mm512_cvtneps_pbh(r0));
                let b1: __m256i = std::mem::transmute(_mm512_cvtneps_pbh(r1));
                let u_lo = _mm256_unpacklo_epi16(b0, b1);
                let u_hi = _mm256_unpackhi_epi16(b0, b1);
                let out0 = _mm256_permute2x128_si256::<0x20>(u_lo, u_hi);
                let out1 = _mm256_permute2x128_si256::<0x31>(u_lo, u_hi);
                let dst = (*panel.add(pair)).0.as_mut_ptr().cast::<__m256i>();
                _mm256_storeu_si256(dst, out0);
                _mm256_storeu_si256(dst.add(1), out1);
            }
        }
        let mut pair = full_pairs;
        if k & 1 != 0 {
            unsafe {
                let r0 = _mm512_loadu_ps(b.add((2 * pair) * ldb + col_base));
                let b0: __m256i = std::mem::transmute(_mm512_cvtneps_pbh(r0));
                let b1 = _mm256_setzero_si256();
                let u_lo = _mm256_unpacklo_epi16(b0, b1);
                let u_hi = _mm256_unpackhi_epi16(b0, b1);
                let out0 = _mm256_permute2x128_si256::<0x20>(u_lo, u_hi);
                let out1 = _mm256_permute2x128_si256::<0x31>(u_lo, u_hi);
                let dst = (*panel.add(pair)).0.as_mut_ptr().cast::<__m256i>();
                _mm256_storeu_si256(dst, out0);
                _mm256_storeu_si256(dst.add(1), out1);
            }
            pair += 1;
        }
        while pair < total_pairs {
            unsafe {
                (*panel.add(pair)).0 = [0u32; 16];
            }
            pair += 1;
        }
    } else {
        for pair in 0..total_pairs {
            let mut row = [0u32; 16];
            let k0 = 2 * pair;
            let k1 = k0 + 1;
            for c in 0..cols {
                let lo = if k0 < k {
                    crate::element::f32_to_bf16(unsafe { *b.add(k0 * ldb + col_base + c) }) as u32
                } else {
                    0
                };
                let hi = if k1 < k {
                    crate::element::f32_to_bf16(unsafe { *b.add(k1 * ldb + col_base + c) }) as u32
                } else {
                    0
                };
                row[c] = lo | (hi << 16);
            }
            unsafe {
                (*panel.add(pair)).0 = row;
            }
        }
    }
}

/// Computes `C[m, n] = scale * (A_bf16[m, k] * B_bf16[n, k]^T)` using AMX-BF16
/// or AVX-512 BF16, where `a_tiles` was pre-packed by [`pack_a_f32_matrix`].
/// Supports arbitrary `n` by stripping across up to `MAX_PANELS * 16` columns.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn gemm_bf16_nt_f32(
    a_tiles: &[u8],
    m: usize,
    b: &[f32],
    n: usize,
    k: usize,
    ldb: usize,
    scale: f32,
    c: &mut [f32],
    ldc: usize,
) {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        assert!(available(), "amx::gemm_bf16_nt_f32 requires AVX-512 BF16 or AMX-BF16");
        assert!(a_tiles.len() >= a_tiles_bytes(m, k), "gemm_bf16_nt_f32 a_tiles too short");
        if m == 0 || n == 0 {
            return;
        }
        check_f32_matrix("gemm_bf16_nt_f32 C", c, m, n, ldc);
        if k == 0 {
            for i in 0..m {
                c[i * ldc..i * ldc + n].fill(0.0);
            }
            return;
        }
        check_f32_matrix("gemm_bf16_nt_f32 B", b, n, k, ldb);

        let k_tiles = k.div_ceil(A_TILE_K);
        let k_pad = k_tiles * A_TILE_K;
        let pairs_len = k_tiles * 16;
        let rows_len = 16 * pairs_len;
        let max_strip = MAX_PANELS * 16;

        SCRATCH.with(|cell| {
            let mut sc_guard = cell.borrow_mut();
            let sc = &mut *sc_guard;
            if sc.w_bf16_rows.len() < rows_len {
                sc.w_bf16_rows.resize(rows_len, 0);
            }
            let mut col_base = 0usize;
            while col_base < n {
                let strip_n = (n - col_base).min(max_strip);
                let num_panels = strip_n.div_ceil(16);
                for p in 0..num_panels {
                    let cols = (strip_n - p * 16).min(16);
                    let panel = &mut sc.b_panels[p];
                    if panel.len() < pairs_len {
                        panel.resize(pairs_len, BTileRow([0u32; 16]));
                    }
                    for r in 0..cols {
                        let b_row = &b[(col_base + p * 16 + r) * ldb..];
                        let dst_u16 = sc.w_bf16_rows[r * pairs_len..(r + 1) * pairs_len]
                            .as_mut_ptr()
                            .cast::<u16>();
                        unsafe {
                            f32_to_bf16_padded(b_row.as_ptr(), dst_u16, k, k_pad);
                        }
                    }
                    if cols < 16 {
                        sc.w_bf16_rows[cols * pairs_len..rows_len].fill(0);
                    }
                    unsafe {
                        transpose_b_panel_avx512(
                            sc.w_bf16_rows.as_ptr(),
                            panel.as_mut_ptr(),
                            k_tiles,
                            pairs_len,
                        );
                    }
                }
                if num_panels == 1 {
                    unsafe {
                        run_amx_bf16_1panel(
                            a_tiles.as_ptr(),
                            sc.b_panels[0].as_ptr().cast::<u8>(),
                            m,
                            k_tiles,
                            |m_row, rows_in_tile, c_tile| {
                                for r in 0..rows_in_tile {
                                    let dst = &mut c[(m_row + r) * ldc + col_base..][..strip_n];
                                    let src = &c_tile[r * 16..r * 16 + strip_n];
                                    for (d, &s) in dst.iter_mut().zip(src) {
                                        *d = s * scale;
                                    }
                                }
                            },
                        );
                    }
                } else {
                    let mut b_ptrs = [std::ptr::null::<u8>(); MAX_PANELS];
                    for p in 0..num_panels {
                        b_ptrs[p] = sc.b_panels[p].as_ptr().cast::<u8>();
                    }
                    unsafe {
                        run_amx_bf16_panels(
                            a_tiles.as_ptr(),
                            &b_ptrs[..num_panels],
                            m,
                            k_tiles,
                            &mut sc.c_tiles,
                            |m_row, rows_in_tile, panel_cs| {
                                for r in 0..rows_in_tile {
                                    let row_off = (m_row + r) * ldc + col_base;
                                    for (p, c_panel) in panel_cs.iter().enumerate() {
                                        let cols = (strip_n - p * 16).min(16);
                                        let dst = &mut c[row_off + p * 16..][..cols];
                                        let src = &c_panel.0[r * 16..r * 16 + cols];
                                        for (d, &s) in dst.iter_mut().zip(src) {
                                            *d = s * scale;
                                        }
                                    }
                                }
                            },
                        );
                    }
                }
                col_base += strip_n;
            }
        });
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        let _ = (a_tiles, m, b, n, k, ldb, scale, c, ldc);
        unreachable!("amx::gemm_bf16_nt_f32 called without AMX-BF16");
    }
}

/// Computes `C[m, n] += A_bf16[m, k] * B_bf16[k, n]` using AMX-BF16 or AVX-512
/// BF16 with direct row-major-to-VNNI B-panel packing (zero 16x16 transpose).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn gemm_bf16_nn_acc_f32(
    a: &[f32],
    m: usize,
    lda: usize,
    b: &[f32],
    n: usize,
    k: usize,
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
) {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        assert!(available(), "amx::gemm_bf16_nn_acc_f32 requires AVX-512 BF16 or AMX-BF16");
        if m == 0 || n == 0 || k == 0 {
            return;
        }
        check_f32_matrix("gemm_bf16_nn_acc_f32 A", a, m, k, lda);
        check_f32_matrix("gemm_bf16_nn_acc_f32 B", b, k, n, ldb);
        check_f32_matrix("gemm_bf16_nn_acc_f32 C", c, m, n, ldc);

        let k_tiles = k.div_ceil(A_TILE_K);
        let pairs_len = k_tiles * 16;
        let max_strip = MAX_PANELS * 16;

        thread_local! {
            static A_TMP: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
        }
        A_TMP.with(|a_cell| {
            let mut a_tiles = a_cell.borrow_mut();
            pack_a_f32_matrix(a, m, k, lda, &mut a_tiles);

            SCRATCH.with(|cell| {
                let mut sc_guard = cell.borrow_mut();
                let sc = &mut *sc_guard;
                let mut col_base = 0usize;
                while col_base < n {
                    let strip_n = (n - col_base).min(max_strip);
                    let num_panels = strip_n.div_ceil(16);
                    for p in 0..num_panels {
                        let cols = (strip_n - p * 16).min(16);
                        let panel = &mut sc.b_panels[p];
                        if panel.len() < pairs_len {
                            panel.resize(pairs_len, BTileRow([0u32; 16]));
                        }
                        unsafe {
                            pack_b_rowmajor_panel_avx512(
                                b.as_ptr(),
                                k,
                                ldb,
                                col_base + p * 16,
                                cols,
                                k_tiles,
                                panel.as_mut_ptr(),
                            );
                        }
                    }
                    if num_panels == 1 {
                        unsafe {
                            run_amx_bf16_1panel(
                                a_tiles.as_ptr(),
                                sc.b_panels[0].as_ptr().cast::<u8>(),
                                m,
                                k_tiles,
                                |m_row, rows_in_tile, c_tile| {
                                    for r in 0..rows_in_tile {
                                        let dst = &mut c[(m_row + r) * ldc + col_base..][..strip_n];
                                        let src = &c_tile[r * 16..r * 16 + strip_n];
                                        for (d, &s) in dst.iter_mut().zip(src) {
                                            *d += s;
                                        }
                                    }
                                },
                            );
                        }
                    } else {
                        let mut b_ptrs = [std::ptr::null::<u8>(); MAX_PANELS];
                        for p in 0..num_panels {
                            b_ptrs[p] = sc.b_panels[p].as_ptr().cast::<u8>();
                        }
                        unsafe {
                            run_amx_bf16_panels(
                                a_tiles.as_ptr(),
                                &b_ptrs[..num_panels],
                                m,
                                k_tiles,
                                &mut sc.c_tiles,
                                |m_row, rows_in_tile, panel_cs| {
                                    for r in 0..rows_in_tile {
                                        let row_off = (m_row + r) * ldc + col_base;
                                        for (p, c_panel) in panel_cs.iter().enumerate() {
                                            let cols = (strip_n - p * 16).min(16);
                                            let dst = &mut c[row_off + p * 16..][..cols];
                                            let src = &c_panel.0[r * 16..r * 16 + cols];
                                            for (d, &s) in dst.iter_mut().zip(src) {
                                                *d += s;
                                            }
                                        }
                                    }
                                },
                            );
                        }
                    }
                    col_base += strip_n;
                }
            });
        });
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        let _ = (a, m, lda, b, n, k, ldb, c, ldc);
        unreachable!("amx::gemm_bf16_nn_acc_f32 called without AMX-BF16");
    }
}

/// Executes 1-pass AMX-BF16 across `1..=MAX_PANELS` B-panels assuming AMX tiles
/// are ALREADY configured by an active [`Bf16TileSession`] (zero per-call
/// `ldtilecfg` / `tilerelease`).
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
unsafe fn run_amx_bf16_panels_live(
    a_tiles: *const u8,
    b_ptrs: &[*const u8],
    m: usize,
    k_tiles: usize,
    c_tiles: &mut Vec<AlignedF32<256>>,
    mut write_tile: impl FnMut(usize, usize, &[AlignedF32<256>]),
) {
    let num_panels = b_ptrs.len();
    debug_assert!((1..=MAX_PANELS).contains(&num_panels));
    let m_tile_stride = k_tiles * A_TILE_BYTES;
    let max_m_tiles = m.div_ceil(16).min(M_BLK_TILES);
    let needed = max_m_tiles * num_panels;
    if c_tiles.len() < needed {
        c_tiles.resize(needed, AlignedF32([0.0f32; 256]));
    }

    let mut m_start = 0usize;
    let mut m_tile_base = 0usize;
    while m_start < m {
        let m_block_rows = (m - m_start).min(M_BLK_TILES * 16);
        let m_block_tiles = m_block_rows.div_ceil(16);
        let c_block = &mut c_tiles[..m_block_tiles * num_panels];

        let mut kb = 0usize;
        while kb < k_tiles {
            let k_len = (k_tiles - kb).min(K_TILES_BLK);
            let k_off = kb * A_TILE_BYTES;
            let acc = kb > 0;

            let mut mt = 0usize;
            while mt < m_block_tiles {
                let has_second = mt + 1 < m_block_tiles;
                let a0_k = unsafe { a_tiles.add((m_tile_base + mt) * m_tile_stride + k_off) };
                if has_second {
                    let a1_k = unsafe { a0_k.add(m_tile_stride) };
                    let (lo_all, hi_all) =
                        c_block[mt * num_panels..(mt + 2) * num_panels].split_at_mut(num_panels);
                    let mut p = 0usize;
                    while p + 1 < num_panels {
                        let (lo_left, lo_right) = lo_all.split_at_mut(p + 1);
                        let (hi_left, hi_right) = hi_all.split_at_mut(p + 1);
                        unsafe {
                            gemm_block_2x2_acc(
                                a0_k,
                                Some(a1_k),
                                b_ptrs[p].add(k_off),
                                b_ptrs[p + 1].add(k_off),
                                k_len,
                                acc,
                                &mut lo_left[p],
                                &mut lo_right[0],
                                &mut hi_left[p],
                                &mut hi_right[0],
                            );
                        }
                        p += 2;
                    }
                    if p < num_panels {
                        unsafe {
                            gemm_block_2x1_acc(
                                a0_k,
                                Some(a1_k),
                                b_ptrs[p].add(k_off),
                                k_len,
                                acc,
                                &mut lo_all[p],
                                &mut hi_all[p],
                            );
                        }
                    }
                    mt += 2;
                } else {
                    let lo_all = &mut c_block[mt * num_panels..(mt + 1) * num_panels];
                    let mut dummy_hi = AlignedF32([0.0f32; 256]);
                    let mut dummy_hi2 = AlignedF32([0.0f32; 256]);
                    let mut p = 0usize;
                    while p + 1 < num_panels {
                        let (lo_left, lo_right) = lo_all.split_at_mut(p + 1);
                        unsafe {
                            gemm_block_2x2_acc(
                                a0_k,
                                None,
                                b_ptrs[p].add(k_off),
                                b_ptrs[p + 1].add(k_off),
                                k_len,
                                acc,
                                &mut lo_left[p],
                                &mut lo_right[0],
                                &mut dummy_hi,
                                &mut dummy_hi2,
                            );
                        }
                        p += 2;
                    }
                    if p < num_panels {
                        unsafe {
                            gemm_block_2x1_acc(
                                a0_k,
                                None,
                                b_ptrs[p].add(k_off),
                                k_len,
                                acc,
                                &mut lo_all[p],
                                &mut dummy_hi,
                            );
                        }
                    }
                    mt += 1;
                }
            }
            kb += k_len;
        }

        for mt in 0..m_block_tiles {
            let m_row = m_start + mt * 16;
            let rows_in_tile = (m - m_row).min(16);
            write_tile(m_row, rows_in_tile, &c_block[mt * num_panels..(mt + 1) * num_panels]);
        }
        m_start += m_block_rows;
        m_tile_base += m_block_tiles;
    }
}

/// Packs row-major F32 `b[n, k]` (`n <= MAX_PANELS * 16`, stride `ldb >= k`)
/// into `n.div_ceil(16)` contiguous VNNI BF16 B-panels in `out_panels` (each
/// panel `k.div_ceil(32) * 1024` bytes) for reuse across repeated `A @ B^T` calls.
#[inline]
pub fn pack_b_nt_bf16_block(b: &[f32], n: usize, k: usize, ldb: usize, out_panels: &mut [u8]) {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        assert!(available(), "amx::pack_b_nt_bf16_block requires AVX-512 BF16 or AMX-BF16");
        if n == 0 || k == 0 {
            return;
        }
        check_f32_matrix("pack_b_nt_bf16_block B", b, n, k, ldb);
        let k_tiles = k.div_ceil(A_TILE_K);
        let k_pad = k_tiles
            .checked_mul(A_TILE_K)
            .expect("pack_b_nt_bf16_block k_pad overflow");
        let pairs_len = k_tiles
            .checked_mul(16)
            .expect("pack_b_nt_bf16_block pairs_len overflow");
        let rows_len = pairs_len
            .checked_mul(16)
            .expect("pack_b_nt_bf16_block rows_len overflow");
        let num_panels = n.div_ceil(16);
        let (panel_bytes, total_bytes) =
            checked_b_panels_extents("pack_b_nt_bf16_block", n, k_tiles);
        assert!(
            out_panels.len() >= total_bytes,
            "pack_b_nt_bf16_block out_panels too short: {} < {total_bytes}",
            out_panels.len(),
        );
        assert!(
            (out_panels.as_ptr() as usize).is_multiple_of(align_of::<BTileRow>()),
            "pack_b_nt_bf16_block out_panels must be 64-byte aligned"
        );
        SCRATCH.with(|cell| {
            let mut sc_guard = cell.borrow_mut();
            let sc = &mut *sc_guard;
            if sc.w_bf16_rows.len() < rows_len {
                sc.w_bf16_rows.resize(rows_len, 0);
            }
            for p in 0..num_panels {
                let cols = (n - p * 16).min(16);
                for r in 0..cols {
                    let b_row = &b[(p * 16 + r) * ldb..];
                    let dst_u16 = sc.w_bf16_rows[r * pairs_len..(r + 1) * pairs_len]
                        .as_mut_ptr()
                        .cast::<u16>();
                    unsafe {
                        f32_to_bf16_padded(b_row.as_ptr(), dst_u16, k, k_pad);
                    }
                }
                if cols < 16 {
                    sc.w_bf16_rows[cols * pairs_len..rows_len].fill(0);
                }
                let dst_panel = unsafe { out_panels.as_mut_ptr().add(p * panel_bytes).cast::<BTileRow>() };
                unsafe {
                    transpose_b_panel_avx512(sc.w_bf16_rows.as_ptr(), dst_panel, k_tiles, pairs_len);
                }
            }
        });
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        let _ = (b, n, k, ldb, out_panels);
        unreachable!("amx::pack_b_nt_bf16_block requires AVX-512 BF16 or AMX-BF16");
    }
}

/// Packs row-major F32 `b[k, n]` (stride `ldb >= n`) into `n.div_ceil(16)`
/// contiguous VNNI BF16 B-panels in `out_panels` (each panel `panel_k_tiles * 1024`
/// bytes, zero-padded to `panel_k_tiles * 32` rows) for reuse across repeated
/// `A @ B` calls.
#[inline]
pub fn pack_b_nn_bf16_block(
    b: &[f32],
    k: usize,
    n: usize,
    ldb: usize,
    panel_k_tiles: usize,
    out_panels: &mut [u8],
) {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        assert!(available(), "amx::pack_b_nn_bf16_block requires AVX-512 BF16 or AMX-BF16");
        if n == 0 || k == 0 {
            return;
        }
        check_f32_matrix("pack_b_nn_bf16_block B", b, k, n, ldb);
        assert!(
            panel_k_tiles >= k.div_ceil(A_TILE_K),
            "pack_b_nn_bf16_block panel_k_tiles ({panel_k_tiles}) < ceil(k/32)"
        );
        let num_panels = n.div_ceil(16);
        let (panel_bytes, total_bytes) =
            checked_b_panels_extents("pack_b_nn_bf16_block", n, panel_k_tiles);
        assert!(
            out_panels.len() >= total_bytes,
            "pack_b_nn_bf16_block out_panels too short: {} < {total_bytes}",
            out_panels.len(),
        );
        assert!(
            (out_panels.as_ptr() as usize).is_multiple_of(align_of::<BTileRow>()),
            "pack_b_nn_bf16_block out_panels must be 64-byte aligned"
        );
        for p in 0..num_panels {
            let cols = (n - p * 16).min(16);
            let dst_panel = unsafe { out_panels.as_mut_ptr().add(p * panel_bytes).cast::<BTileRow>() };
            unsafe {
                pack_b_rowmajor_panel_avx512(
                    b.as_ptr(),
                    k,
                    ldb,
                    p * 16,
                    cols,
                    panel_k_tiles,
                    dst_panel,
                );
            }
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        let _ = (b, k, n, ldb, panel_k_tiles, out_panels);
        unreachable!("amx::pack_b_nn_bf16_block requires AVX-512 BF16 or AMX-BF16");
    }
}

/// RAII handle holding Intel AMX-BF16 tile configuration (`ldtilecfg`) live
/// across a sequence of BF16 GEMMs (such as FlashAttention's key-block loop),
/// releasing tiles once on drop (`tilerelease`).
pub struct Bf16TileSession {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    _guard: TileGuard,
}

impl Bf16TileSession {
    /// Configures Intel AMX-BF16 `16x64B` tiles once for the duration of the
    /// session. Panics if [`amx_bf16_available`] is false.
    #[inline]
    pub fn new() -> Self {
        assert!(amx_bf16_available(), "amx::Bf16TileSession requires Intel AMX-BF16");
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        {
            // SAFETY: `amx_bf16_available()` verified above.
            let guard = unsafe { configure_tiles() };
            Self { _guard: guard }
        }
        #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
        {
            unreachable!("amx::Bf16TileSession requires Intel AMX-BF16");
        }
    }

    /// Computes `C[m, n] = scale * (A_bf16[m, k] * B_bf16[n, k]^T)` using
    /// pre-packed `a_tiles` and the active AMX tile configuration.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn gemm_nt_prepacked(
        &mut self,
        a_tiles: &[u8],
        m: usize,
        b: &[f32],
        n: usize,
        k: usize,
        ldb: usize,
        scale: f32,
        c: &mut [f32],
        ldc: usize,
    ) {
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        {
            assert!(a_tiles.len() >= a_tiles_bytes(m, k), "Bf16TileSession::gemm_nt_prepacked a_tiles too short");
            if m == 0 || n == 0 {
                return;
            }
            check_f32_matrix("Bf16TileSession::gemm_nt_prepacked C", c, m, n, ldc);
            if k == 0 {
                for i in 0..m {
                    c[i * ldc..i * ldc + n].fill(0.0);
                }
                return;
            }
            check_f32_matrix("Bf16TileSession::gemm_nt_prepacked B", b, n, k, ldb);

            let k_tiles = k.div_ceil(A_TILE_K);
            let k_pad = k_tiles * A_TILE_K;
            let pairs_len = k_tiles * 16;
            let rows_len = 16 * pairs_len;
            let max_strip = MAX_PANELS * 16;

            SCRATCH.with(|cell| {
                let mut sc_guard = cell.borrow_mut();
                let sc = &mut *sc_guard;
                if sc.w_bf16_rows.len() < rows_len {
                    sc.w_bf16_rows.resize(rows_len, 0);
                }
                let mut col_base = 0usize;
                while col_base < n {
                    let strip_n = (n - col_base).min(max_strip);
                    let num_panels = strip_n.div_ceil(16);
                    for p in 0..num_panels {
                        let cols = (strip_n - p * 16).min(16);
                        let panel = &mut sc.b_panels[p];
                        if panel.len() < pairs_len {
                            panel.resize(pairs_len, BTileRow([0u32; 16]));
                        }
                        for r in 0..cols {
                            let b_row = &b[(col_base + p * 16 + r) * ldb..];
                            let dst_u16 = sc.w_bf16_rows[r * pairs_len..(r + 1) * pairs_len]
                                .as_mut_ptr()
                                .cast::<u16>();
                            unsafe {
                                f32_to_bf16_padded(b_row.as_ptr(), dst_u16, k, k_pad);
                            }
                        }
                        if cols < 16 {
                            sc.w_bf16_rows[cols * pairs_len..rows_len].fill(0);
                        }
                        unsafe {
                            transpose_b_panel_avx512(
                                sc.w_bf16_rows.as_ptr(),
                                panel.as_mut_ptr(),
                                k_tiles,
                                pairs_len,
                            );
                        }
                    }
                    let mut b_ptrs = [std::ptr::null::<u8>(); MAX_PANELS];
                    for p in 0..num_panels {
                        b_ptrs[p] = sc.b_panels[p].as_ptr().cast::<u8>();
                    }
                    unsafe {
                        run_amx_bf16_panels_live(
                            a_tiles.as_ptr(),
                            &b_ptrs[..num_panels],
                            m,
                            k_tiles,
                            &mut sc.c_tiles,
                            |m_row, rows_in_tile, panel_cs| {
                                for r in 0..rows_in_tile {
                                    let row_off = (m_row + r) * ldc + col_base;
                                    for (p, c_panel) in panel_cs.iter().enumerate() {
                                        let cols = (strip_n - p * 16).min(16);
                                        let dst = &mut c[row_off + p * 16..][..cols];
                                        let src = &c_panel.0[r * 16..r * 16 + cols];
                                        for (d, &s) in dst.iter_mut().zip(src) {
                                            *d = s * scale;
                                        }
                                    }
                                }
                            },
                        );
                    }
                    col_base += strip_n;
                }
            });
        }
        #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
        {
            let _ = (a_tiles, m, b, n, k, ldb, scale, c, ldc);
            unreachable!("amx::Bf16TileSession::gemm_nt_prepacked requires Intel AMX-BF16");
        }
    }

    /// Computes `C[m, n] += A_bf16[m, k] * B_bf16[k, n]` using the active AMX
    /// tile configuration with direct row-major-to-VNNI B-panel packing.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn gemm_nn_acc(
        &mut self,
        a: &[f32],
        m: usize,
        lda: usize,
        b: &[f32],
        n: usize,
        k: usize,
        ldb: usize,
        c: &mut [f32],
        ldc: usize,
    ) {
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        {
            if m == 0 || n == 0 || k == 0 {
                return;
            }
            check_f32_matrix("Bf16TileSession::gemm_nn_acc A", a, m, k, lda);
            check_f32_matrix("Bf16TileSession::gemm_nn_acc B", b, k, n, ldb);
            check_f32_matrix("Bf16TileSession::gemm_nn_acc C", c, m, n, ldc);

            let k_tiles = k.div_ceil(A_TILE_K);
            let pairs_len = k_tiles * 16;
            let max_strip = MAX_PANELS * 16;

            thread_local! {
                static A_SESS: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
            }
            A_SESS.with(|a_cell| {
                let mut a_tiles = a_cell.borrow_mut();
                let needed = a_tiles_bytes(m, k);
                if a_tiles.len() < needed {
                    a_tiles.resize(needed, 0);
                }
                unsafe {
                    pack_a_f32_matrix_avx512(a.as_ptr(), m, k, lda, a_tiles.as_mut_ptr());
                }
                SCRATCH.with(|cell| {
                    let mut sc_guard = cell.borrow_mut();
                    let sc = &mut *sc_guard;
                    let mut col_base = 0usize;
                    while col_base < n {
                        let strip_n = (n - col_base).min(max_strip);
                        let num_panels = strip_n.div_ceil(16);
                        for p in 0..num_panels {
                            let cols = (strip_n - p * 16).min(16);
                            let panel = &mut sc.b_panels[p];
                            if panel.len() < pairs_len {
                                panel.resize(pairs_len, BTileRow([0u32; 16]));
                            }
                            unsafe {
                                pack_b_rowmajor_panel_avx512(
                                    b.as_ptr(),
                                    k,
                                    ldb,
                                    col_base + p * 16,
                                    cols,
                                    k_tiles,
                                    panel.as_mut_ptr(),
                                );
                            }
                        }
                        let mut b_ptrs = [std::ptr::null::<u8>(); MAX_PANELS];
                        for p in 0..num_panels {
                            b_ptrs[p] = sc.b_panels[p].as_ptr().cast::<u8>();
                        }
                        unsafe {
                            run_amx_bf16_panels_live(
                                a_tiles.as_ptr(),
                                &b_ptrs[..num_panels],
                                m,
                                k_tiles,
                                &mut sc.c_tiles,
                                |m_row, rows_in_tile, panel_cs| {
                                    for r in 0..rows_in_tile {
                                        let row_off = (m_row + r) * ldc + col_base;
                                        for (p, c_panel) in panel_cs.iter().enumerate() {
                                            let cols = (strip_n - p * 16).min(16);
                                            let dst = &mut c[row_off + p * 16..][..cols];
                                            let src = &c_panel.0[r * 16..r * 16 + cols];
                                            for (d, &s) in dst.iter_mut().zip(src) {
                                                *d += s;
                                            }
                                        }
                                    }
                                },
                            );
                        }
                        col_base += strip_n;
                    }
                });
            });
        }
        #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
        {
            let _ = (a, m, lda, b, n, k, ldb, c, ldc);
            unreachable!("amx::Bf16TileSession::gemm_nn_acc requires Intel AMX-BF16");
        }
    }

    /// Computes `C[m, n] = scale * (A_bf16[m, k] * B_bf16[n, k]^T)` using BOTH
    /// pre-packed `a_tiles` and pre-packed `b_panels` (zero B conversion or transpose).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn gemm_nt_prepacked_b(
        &mut self,
        a_tiles: &[u8],
        m: usize,
        b_panels: &[u8],
        n: usize,
        k: usize,
        scale: f32,
        c: &mut [f32],
        ldc: usize,
    ) {
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        {
            assert!(a_tiles.len() >= a_tiles_bytes(m, k), "gemm_nt_prepacked_b a_tiles too short");
            if m == 0 || n == 0 {
                return;
            }
            check_f32_matrix("Bf16TileSession::gemm_nt_prepacked_b C", c, m, n, ldc);
            if k == 0 {
                for i in 0..m {
                    c[i * ldc..i * ldc + n].fill(0.0);
                }
                return;
            }
            let k_tiles = k.div_ceil(A_TILE_K);
            let (panel_bytes, total_bytes) =
                checked_b_panels_extents("gemm_nt_prepacked_b", n, k_tiles);
            assert!(
                b_panels.len() >= total_bytes,
                "gemm_nt_prepacked_b b_panels too short: {} < {total_bytes}",
                b_panels.len(),
            );
            let max_strip = MAX_PANELS * 16;
            SCRATCH.with(|cell| {
                let mut sc_guard = cell.borrow_mut();
                let sc = &mut *sc_guard;
                let mut col_base = 0usize;
                while col_base < n {
                    let strip_n = (n - col_base).min(max_strip);
                    let p_base = col_base / 16;
                    let num_panels = strip_n.div_ceil(16);
                    let mut b_ptrs = [std::ptr::null::<u8>(); MAX_PANELS];
                    for p in 0..num_panels {
                        b_ptrs[p] = unsafe { b_panels.as_ptr().add((p_base + p) * panel_bytes) };
                    }
                    unsafe {
                        run_amx_bf16_panels_live(
                            a_tiles.as_ptr(),
                            &b_ptrs[..num_panels],
                            m,
                            k_tiles,
                            &mut sc.c_tiles,
                            |m_row, rows_in_tile, panel_cs| {
                                for r in 0..rows_in_tile {
                                    let row_off = (m_row + r) * ldc + col_base;
                                    for (p, c_panel) in panel_cs.iter().enumerate() {
                                        let cols = (strip_n - p * 16).min(16);
                                        let dst = &mut c[row_off + p * 16..][..cols];
                                        let src = &c_panel.0[r * 16..r * 16 + cols];
                                        for (d, &s) in dst.iter_mut().zip(src) {
                                            *d = s * scale;
                                        }
                                    }
                                }
                            },
                        );
                    }
                    col_base += strip_n;
                }
            });
        }
        #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
        {
            let _ = (a_tiles, m, b_panels, n, k, scale, c, ldc);
            unreachable!("amx::Bf16TileSession::gemm_nt_prepacked_b requires Intel AMX-BF16");
        }
    }

    /// Computes `C[m, n] += A_bf16[m, k] * B_bf16[k, n]` using pre-packed
    /// `b_panels` (stride `panel_k_tiles * 1024` bytes per 16-col panel, zero B
    /// conversion or packing).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn gemm_nn_acc_prepacked_b(
        &mut self,
        a: &[f32],
        m: usize,
        lda: usize,
        b_panels: &[u8],
        panel_k_tiles: usize,
        n: usize,
        k: usize,
        c: &mut [f32],
        ldc: usize,
    ) {
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        {
            if m == 0 || n == 0 || k == 0 {
                return;
            }
            check_f32_matrix("Bf16TileSession::gemm_nn_acc_prepacked_b A", a, m, k, lda);
            check_f32_matrix("Bf16TileSession::gemm_nn_acc_prepacked_b C", c, m, n, ldc);
            let k_tiles = k.div_ceil(A_TILE_K);
            assert!(panel_k_tiles >= k_tiles, "gemm_nn_acc_prepacked_b panel_k_tiles < k_tiles");
            let (panel_bytes, total_bytes) =
                checked_b_panels_extents("gemm_nn_acc_prepacked_b", n, panel_k_tiles);
            assert!(
                b_panels.len() >= total_bytes,
                "gemm_nn_acc_prepacked_b b_panels too short: {} < {total_bytes}",
                b_panels.len(),
            );
            let max_strip = MAX_PANELS * 16;

            thread_local! {
                static A_SESS_PRE: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
            }
            A_SESS_PRE.with(|a_cell| {
                let mut a_tiles = a_cell.borrow_mut();
                let needed = a_tiles_bytes(m, k);
                if a_tiles.len() < needed {
                    a_tiles.resize(needed, 0);
                }
                unsafe {
                    pack_a_f32_matrix_avx512(a.as_ptr(), m, k, lda, a_tiles.as_mut_ptr());
                }
                SCRATCH.with(|cell| {
                    let mut sc_guard = cell.borrow_mut();
                    let sc = &mut *sc_guard;
                    let mut col_base = 0usize;
                    while col_base < n {
                        let strip_n = (n - col_base).min(max_strip);
                        let p_base = col_base / 16;
                        let num_panels = strip_n.div_ceil(16);
                        let mut b_ptrs = [std::ptr::null::<u8>(); MAX_PANELS];
                        for p in 0..num_panels {
                            b_ptrs[p] = unsafe { b_panels.as_ptr().add((p_base + p) * panel_bytes) };
                        }
                        unsafe {
                            run_amx_bf16_panels_live(
                                a_tiles.as_ptr(),
                                &b_ptrs[..num_panels],
                                m,
                                k_tiles,
                                &mut sc.c_tiles,
                                |m_row, rows_in_tile, panel_cs| {
                                    for r in 0..rows_in_tile {
                                        let row_off = (m_row + r) * ldc + col_base;
                                        for (p, c_panel) in panel_cs.iter().enumerate() {
                                            let cols = (strip_n - p * 16).min(16);
                                            let dst = &mut c[row_off + p * 16..][..cols];
                                            let src = &c_panel.0[r * 16..r * 16 + cols];
                                            for (d, &s) in dst.iter_mut().zip(src) {
                                                *d += s;
                                            }
                                        }
                                    }
                                },
                            );
                        }
                        col_base += strip_n;
                    }
                });
            });
        }
        #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
        {
            let _ = (a, m, lda, b_panels, panel_k_tiles, n, k, c, ldc);
            unreachable!("amx::Bf16TileSession::gemm_nn_acc_prepacked_b requires Intel AMX-BF16");
        }
    }
}

impl Default for Bf16TileSession {
    fn default() -> Self {
        Self::new()
    }
}
