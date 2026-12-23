//! Dense element types: the storage of dense tensors, and for `f32`, `bf16`
//! and `f16` their conversions to and from `f32`.
//!
//! Conversions round to nearest, ties to even, and keep NaN payloads quiet,
//! the same contract as the GPU native libraries' compiler conversions. They
//! are written in integer arithmetic, so every tier produces the same bits.

/// A dense element type a CPU kernel can be generic over: its storage, which
/// a kernel may move bit for bit.
pub trait Element: Copy + Send + Sync + 'static {
    /// The stored element.
    type Storage: Copy + Send + Sync + Default + 'static;
    /// What a kernel gets of a row it writes. A dense float element's is a [`Store`], which
    /// stores only values rounded to the element; any other element's is its raw slice.
    type Writable<'a>;
    /// The registry name (`f32`, `u32`, ...).
    const NAME: &'static str;
    const BYTES: usize;

    /// `row` as a kernel writes it.
    fn writable(row: &mut [Self::Storage]) -> Self::Writable<'_>;

    /// Moves `values`, elements a tensor of this element holds, into the start of `row` bit for
    /// bit.
    fn move_stored(row: &mut Self::Writable<'_>, values: Stored<'_, Self>);
}

/// Elements of `E` as a tensor of `E` holds them: the only source of a bit move into a row
/// ([`Element::move_stored`]). Only a view of a tensor of `E` gives one
/// ([`crate::tensor::Tensor::stored`], [`crate::slab::SlabTensor::stored`]), so a bit move
/// publishes no bits but stored elements of `E`.
pub struct Stored<'a, E: Element>(&'a [E::Storage]);

impl<E: Element> Clone for Stored<'_, E> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<E: Element> Copy for Stored<'_, E> {}

impl<'a, E: Element> Stored<'a, E> {
    /// `values`, which a tensor of `E` holds.
    #[inline(always)]
    pub(crate) fn of(values: &'a [E::Storage]) -> Self {
        Self(values)
    }

    /// Elements `range` of these.
    #[inline(always)]
    pub fn part(self, range: std::ops::Range<usize>) -> Self {
        Self(&self.0[range])
    }

    /// The stored elements, read-only.
    #[inline(always)]
    pub fn storage(self) -> &'a [E::Storage] {
        self.0
    }
}

/// The row of a dense float element a kernel writes, by values: every store rounds to the element
/// ([`Dense::narrow`]), and no raw storage is
/// exposed. A kernel cannot publish a value any other way.
pub struct Store<'a, E: Element> {
    row: &'a mut [E::Storage],
}

/// One element of a [`Store`].
pub struct Slot<'a, E: Element>(&'a mut E::Storage);

impl<E: Dense> Slot<'_, E> {
    #[inline(always)]
    pub fn set(self, value: f32) {
        *self.0 = E::narrow(value);
    }
}

impl<'a, E: Dense> Store<'a, E> {
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.row.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.row.is_empty()
    }

    /// Stores `value` rounded to `E` at `index`.
    #[inline(always)]
    pub fn set(&mut self, index: usize, value: f32) {
        self.row[index] = E::narrow(value);
    }

    /// The value stored at `index`, widened.
    #[inline(always)]
    pub fn get(&self, index: usize) -> f32 {
        E::widen(self.row[index])
    }

    /// Stores `value` rounded to `E` at every index.
    #[inline(always)]
    pub fn fill(&mut self, value: f32) {
        self.row.fill(E::narrow(value));
    }

    /// Stores each of `values` rounded to `E`, from the start.
    #[inline(always)]
    pub fn store(&mut self, values: &[f32]) {
        E::narrow_slice(values, &mut self.row[..values.len()]);
    }

    /// Moves `values`, elements a tensor of `E` holds (a row relocated, never one computed), here
    /// bit for bit, from the start.
    #[inline(always)]
    pub fn move_stored(&mut self, values: Stored<'_, E>) {
        self.row[..values.0.len()].copy_from_slice(values.0);
    }

    #[inline(always)]
    pub fn iter_mut(&mut self) -> impl Iterator<Item = Slot<'_, E>> {
        self.row.iter_mut().map(Slot)
    }

    #[inline(always)]
    pub fn chunks_exact_mut(&mut self, size: usize) -> impl Iterator<Item = Store<'_, E>> {
        self.row.chunks_exact_mut(size).map(|row| Store { row })
    }

    #[inline(always)]
    pub fn split_at_mut(&mut self, middle: usize) -> (Store<'_, E>, Store<'_, E>) {
        let (low, high) = self.row.split_at_mut(middle);
        (Store { row: low }, Store { row: high })
    }

    /// The part of the row from `start` on.
    #[inline(always)]
    pub fn tail_mut(&mut self, start: usize) -> Store<'_, E> {
        Store { row: &mut self.row[start..] }
    }

    /// The `length` elements from `start`.
    #[inline(always)]
    pub fn part_mut(&mut self, start: usize, length: usize) -> Store<'_, E> {
        Store { row: &mut self.row[start..start + length] }
    }

    /// This store again, for a callee that takes it by value.
    #[inline(always)]
    pub fn reborrow(&mut self) -> Store<'_, E> {
        Store { row: &mut *self.row }
    }
}

impl Store<'_, F32> {
    /// Fills the row as F32 values in place (a computation over the whole row, such as a decode
    /// that returns its values in a slice). The raw slice lives only inside `fill`; every F32 is
    /// already an element of F32.
    #[inline(always)]
    pub fn compute<R>(&mut self, fill: impl FnOnce(&mut [f32]) -> R) -> R {
        fill(&mut *self.row)
    }
}

/// A dense floating element type: an [`Element`] with exact conversions to
/// and from `f32`.
pub trait Dense: for<'a> Element<Writable<'a> = Store<'a, Self>> {
    fn widen(value: Self::Storage) -> f32;
    fn narrow(value: f32) -> Self::Storage;

    /// `value` rounded to this element and widened again: the value a
    /// portable body publishes when it stores to this element.
    #[inline(always)]
    fn round(value: f32) -> f32 {
        Self::widen(Self::narrow(value))
    }

    /// The eight values at `values` widened, each exactly as
    /// [`Dense::widen`]: its AVX2 vector form.
    ///
    /// # Safety
    /// `values` holds eight values, and the calling tier has AVX2.
    #[cfg(target_arch = "x86_64")]
    unsafe fn widen_x86(values: *const Self::Storage) -> std::arch::x86_64::__m256;

    /// The eight values at `values` widened, each exactly as
    /// [`Dense::widen`]: its NEON vector form, values 0..4 and 4..8.
    ///
    /// # Safety
    /// `values` holds eight values.
    #[cfg(target_arch = "aarch64")]
    unsafe fn widen_neon(values: *const Self::Storage) -> [std::arch::aarch64::float32x4_t; 2];

    /// The eight values in `values` narrowed into `out`, each exactly as
    /// [`Dense::narrow`]: its AVX2 (+ F16C for `F16`) vector form.
    ///
    /// # Safety
    /// `out` holds space for eight values, and the calling tier has AVX2
    /// (and F16C for `F16`).
    #[cfg(target_arch = "x86_64")]
    unsafe fn narrow_x86(values: std::arch::x86_64::__m256, out: *mut Self::Storage);

    /// The eight values in `values` (0..4 and 4..8) narrowed into `out`,
    /// each exactly as [`Dense::narrow`]: its NEON vector form.
    ///
    /// # Safety
    /// `out` holds space for eight values.
    #[cfg(target_arch = "aarch64")]
    unsafe fn narrow_neon(values: [std::arch::aarch64::float32x4_t; 2], out: *mut Self::Storage);

    /// Narrows every value in `values` into `out[..values.len()]`, each
    /// bit-for-bit as [`Dense::narrow`].
    #[inline(always)]
    fn narrow_slice(values: &[f32], out: &mut [Self::Storage]) {
        let out = &mut out[..values.len()];
        #[cfg(target_arch = "x86_64")]
        let offset = if values.len() >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            #[inline]
            #[target_feature(enable = "avx2,f16c")]
            unsafe fn narrow_chunks<E: Dense>(values: &[f32], out: &mut [E::Storage]) -> usize {
                let chunks = values.len() / 8;
                for i in 0..chunks {
                    unsafe {
                        let v = std::arch::x86_64::_mm256_loadu_ps(values.as_ptr().add(i * 8));
                        E::narrow_x86(v, out.as_mut_ptr().add(i * 8));
                    }
                }
                chunks * 8
            }
            unsafe { narrow_chunks::<Self>(values, out) }
        } else {
            0
        };
        #[cfg(target_arch = "aarch64")]
        let offset = {
            let chunks = values.len() / 8;
            for i in 0..chunks {
                unsafe {
                    let lo = std::arch::aarch64::vld1q_f32(values.as_ptr().add(i * 8));
                    let hi = std::arch::aarch64::vld1q_f32(values.as_ptr().add(i * 8 + 4));
                    Self::narrow_neon([lo, hi], out.as_mut_ptr().add(i * 8));
                }
            }
            chunks * 8
        };
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let offset = 0;
        for (target, value) in out[offset..].iter_mut().zip(&values[offset..]) {
            *target = Self::narrow(*value);
        }
    }
}

macro_rules! elements {
    ($($(#[$doc:meta])* $name:ident: $storage:ty, $registry:literal, $kind:ident;)*) => {
        $(
            $(#[$doc])*
            #[derive(Clone, Copy, Debug)]
            pub struct $name;

            elements!(@element $name, $storage, $registry, $kind);
        )*
    };
    (@element $name:ident, $storage:ty, $registry:literal, dense) => {
        impl Element for $name {
            type Storage = $storage;
            type Writable<'a> = Store<'a, $name>;
            const NAME: &'static str = $registry;
            const BYTES: usize = std::mem::size_of::<$storage>();

            #[inline(always)]
            fn writable(row: &mut [$storage]) -> Store<'_, $name> {
                Store { row }
            }

            #[inline(always)]
            fn move_stored(row: &mut Store<'_, $name>, values: Stored<'_, $name>) {
                row.move_stored(values)
            }
        }
    };
    (@element $name:ident, $storage:ty, $registry:literal, plain) => {
        impl Element for $name {
            type Storage = $storage;
            type Writable<'a> = &'a mut [$storage];
            const NAME: &'static str = $registry;
            const BYTES: usize = std::mem::size_of::<$storage>();

            #[inline(always)]
            fn writable(row: &mut [$storage]) -> &mut [$storage] {
                row
            }

            #[inline(always)]
            fn move_stored(row: &mut &mut [$storage], values: Stored<'_, $name>) {
                row[..values.0.len()].copy_from_slice(values.0);
            }
        }
    };
}

elements! {
    /// The `f32` element.
    F32: f32, "f32", dense;
    /// The `bf16` element.
    Bf16: u16, "bf16", dense;
    /// The `f16` element.
    F16: u16, "f16", dense;
    /// The `i32` element.
    I32: i32, "i32", plain;
    /// The `u32` element.
    U32: u32, "u32", plain;
    /// The `u64` element.
    U64: u64, "u64", plain;
}

impl Dense for F32 {
    #[inline(always)]
    fn widen(value: f32) -> f32 {
        value
    }

    #[inline(always)]
    fn narrow(value: f32) -> f32 {
        value
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn widen_x86(values: *const f32) -> std::arch::x86_64::__m256 {
        unsafe { std::arch::x86_64::_mm256_loadu_ps(values) }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn widen_neon(values: *const f32) -> [std::arch::aarch64::float32x4_t; 2] {
        use std::arch::aarch64::*;
        unsafe { [vld1q_f32(values), vld1q_f32(values.add(4))] }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn narrow_x86(values: std::arch::x86_64::__m256, out: *mut f32) {
        unsafe { std::arch::x86_64::_mm256_storeu_ps(out, values) }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn narrow_neon(values: [std::arch::aarch64::float32x4_t; 2], out: *mut f32) {
        use std::arch::aarch64::*;
        unsafe {
            vst1q_f32(out, values[0]);
            vst1q_f32(out.add(4), values[1]);
        }
    }

    #[inline(always)]
    fn narrow_slice(values: &[f32], out: &mut [f32]) {
        out[..values.len()].copy_from_slice(values);
    }
}

impl Dense for Bf16 {
    #[inline(always)]
    fn widen(value: u16) -> f32 {
        bf16_to_f32(value)
    }

    #[inline(always)]
    fn narrow(value: f32) -> u16 {
        f32_to_bf16(value)
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn widen_x86(values: *const u16) -> std::arch::x86_64::__m256 {
        use std::arch::x86_64::*;
        unsafe {
            let words = _mm256_cvtepu16_epi32(_mm_loadu_si128(values.cast()));
            _mm256_castsi256_ps(_mm256_slli_epi32::<16>(words))
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn widen_neon(values: *const u16) -> [std::arch::aarch64::float32x4_t; 2] {
        use std::arch::aarch64::*;
        unsafe {
            let words = vld1q_u16(values);
            [
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(words))),
                vreinterpretq_f32_u32(vshll_high_n_u16::<16>(words)),
            ]
        }
    }

    /// Branchless [`f32_to_bf16`] lane by lane, NaN quiet-bit and payload included.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn narrow_x86(values: std::arch::x86_64::__m256, out: *mut u16) {
        use std::arch::x86_64::*;
        unsafe {
            let bits = _mm256_castps_si256(values);
            let abs = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fff_ffff));
            let is_nan = _mm256_cmpgt_epi32(abs, _mm256_set1_epi32(0x7f80_0000));
            let shifted = _mm256_srli_epi32::<16>(bits);
            let lsb = _mm256_and_si256(shifted, _mm256_set1_epi32(1));
            let rounding = _mm256_add_epi32(_mm256_set1_epi32(0x7fff), lsb);
            let rounded = _mm256_srli_epi32::<16>(_mm256_add_epi32(bits, rounding));
            let nan = _mm256_or_si256(shifted, _mm256_set1_epi32(0x0040));
            let result = _mm256_blendv_epi8(rounded, nan, is_nan);
            let lo = _mm256_castsi256_si128(result);
            let hi = _mm256_extracti128_si256::<1>(result);
            _mm_storeu_si128(out.cast(), _mm_packus_epi32(lo, hi));
        }
    }

    /// Branchless [`f32_to_bf16`] lane by lane, NaN quiet-bit and payload included.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn narrow_neon(values: [std::arch::aarch64::float32x4_t; 2], out: *mut u16) {
        use std::arch::aarch64::*;
        unsafe {
            let narrow4 = |v: float32x4_t| -> uint16x4_t {
                let bits = vreinterpretq_u32_f32(v);
                let abs = vandq_u32(bits, vdupq_n_u32(0x7fff_ffff));
                let is_nan = vcgtq_u32(abs, vdupq_n_u32(0x7f80_0000));
                let shifted = vshrq_n_u32::<16>(bits);
                let lsb = vandq_u32(shifted, vdupq_n_u32(1));
                let rounding = vaddq_u32(vdupq_n_u32(0x7fff), lsb);
                let rounded = vshrq_n_u32::<16>(vaddq_u32(bits, rounding));
                let nan = vorrq_u32(shifted, vdupq_n_u32(0x0040));
                vmovn_u32(vbslq_u32(is_nan, nan, rounded))
            };
            vst1q_u16(out, vcombine_u16(narrow4(values[0]), narrow4(values[1])));
        }
    }
}

impl Dense for F16 {
    #[inline(always)]
    fn widen(value: u16) -> f32 {
        f16_to_f32(value)
    }

    #[inline(always)]
    fn narrow(value: f32) -> u16 {
        f32_to_f16(value)
    }

    /// [`f16_to_f32`]'s steps lane by lane, NaN payloads included.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn widen_x86(values: *const u16) -> std::arch::x86_64::__m256 {
        use std::arch::x86_64::*;
        // A function, not a closure: a closure would not take the caller's
        // features, and its intrinsic would compile as a call.
        #[inline(always)]
        unsafe fn word(bits: u32) -> __m256i {
            unsafe { _mm256_set1_epi32(bits as i32) }
        }
        unsafe {
            let value = _mm256_cvtepu16_epi32(_mm_loadu_si128(values.cast()));
            let magnitude = _mm256_slli_epi32::<13>(_mm256_and_si256(value, word(0x7fff)));
            let exponent = _mm256_and_si256(magnitude, word(0x0f80_0000));
            let normal = _mm256_add_epi32(magnitude, word(0x3800_0000));
            let special = _mm256_add_epi32(normal, word(0x3800_0000));
            let subnormal = _mm256_castps_si256(_mm256_sub_ps(
                _mm256_castsi256_ps(_mm256_add_epi32(normal, word(0x0080_0000))),
                _mm256_castsi256_ps(word(0x3880_0000)),
            ));
            let bits = _mm256_blendv_epi8(
                _mm256_blendv_epi8(
                    normal,
                    subnormal,
                    _mm256_cmpeq_epi32(exponent, _mm256_setzero_si256()),
                ),
                special,
                _mm256_cmpeq_epi32(exponent, word(0x0f80_0000)),
            );
            let sign = _mm256_slli_epi32::<16>(_mm256_and_si256(value, word(0x8000)));
            _mm256_castsi256_ps(_mm256_or_si256(bits, sign))
        }
    }

    /// [`f16_to_f32`]'s steps lane by lane, NaN payloads included.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn widen_neon(values: *const u16) -> [std::arch::aarch64::float32x4_t; 2] {
        use std::arch::aarch64::*;
        unsafe {
            // The sign and magnitude separate on the eight 16-bit words at
            // once, and each widens with its shift in one instruction.
            let words = vld1q_u16(values);
            let (magnitudes, signs) = (
                vandq_u16(words, vdupq_n_u16(0x7fff)),
                vandq_u16(words, vdupq_n_u16(0x8000)),
            );
            let widen = |magnitude: uint32x4_t, sign: uint32x4_t| {
                let exponent = vandq_u32(magnitude, vdupq_n_u32(0x0f80_0000));
                let normal = vaddq_u32(magnitude, vdupq_n_u32(0x3800_0000));
                let special = vaddq_u32(normal, vdupq_n_u32(0x3800_0000));
                let subnormal = vreinterpretq_u32_f32(vsubq_f32(
                    vreinterpretq_f32_u32(vaddq_u32(normal, vdupq_n_u32(0x0080_0000))),
                    vreinterpretq_f32_u32(vdupq_n_u32(0x3880_0000)),
                ));
                let bits = vbslq_u32(
                    vceqq_u32(exponent, vdupq_n_u32(0x0f80_0000)),
                    special,
                    vbslq_u32(vceqzq_u32(exponent), subnormal, normal),
                );
                vreinterpretq_f32_u32(vorrq_u32(bits, sign))
            };
            [
                widen(
                    vshll_n_u16::<13>(vget_low_u16(magnitudes)),
                    vshll_n_u16::<16>(vget_low_u16(signs)),
                ),
                widen(
                    vshll_high_n_u16::<13>(magnitudes),
                    vshll_high_n_u16::<16>(signs),
                ),
            ]
        }
    }

    /// Hardware F16C round-to-nearest-even narrowing, bit-exact with [`f32_to_f16`].
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn narrow_x86(values: std::arch::x86_64::__m256, out: *mut u16) {
        use std::arch::x86_64::*;
        unsafe {
            let packed = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(values);
            _mm_storeu_si128(out.cast(), packed);
        }
    }

    /// Baseline ARMv8 AdvSIMD `fcvtn`/`fcvtn2` round-to-nearest-even narrowing,
    /// bit-exact with [`f32_to_f16`].
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn narrow_neon(values: [std::arch::aarch64::float32x4_t; 2], out: *mut u16) {
        use std::arch::aarch64::*;
        let packed: uint16x8_t;
        // Rust's f16 NEON intrinsics are not stable yet; `fcvtn`/`fcvtn2` are
        // baseline ARMv8.0-A AdvSIMD. `out` is early-clobber (`out`, not
        // `lateout`) because `fcvtn` writes it before `fcvtn2` reads `hi`.
        unsafe {
            std::arch::asm!(
                "fcvtn {out:v}.4h, {lo:v}.4s",
                "fcvtn2 {out:v}.8h, {hi:v}.4s",
                lo = in(vreg) values[0],
                hi = in(vreg) values[1],
                out = out(vreg) packed,
                options(pure, nomem, nostack, preserves_flags),
            );
            vst1q_u16(out, packed);
        }
    }
}

#[inline(always)]
pub fn bf16_to_f32(value: u16) -> f32 {
    f32::from_bits(u32::from(value) << 16)
}

#[inline(always)]
pub fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let rounding = 0x7fff + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding) >> 16) as u16
}

/// Exact and branchless, so it vectorizes, and no operand or result of its
/// float arithmetic is subnormal: CPU workers keep denormals, and x86 cores
/// take a microcode assist on every subnormal operand, which quantized
/// scales (often subnormal halves) would hit on every block. Rebiasing the
/// exponent places a normal or special half; a subnormal half's mantissa
/// placed under the exponent of 2^-14 denotes 2^-14 plus the half's value,
/// so one exact subtraction of 2^-14 gives it.
#[inline(always)]
pub fn f16_to_f32(value: u16) -> f32 {
    let magnitude = u32::from(value & 0x7fff) << 13;
    let exponent = magnitude & 0x0f80_0000;
    let normal = magnitude + 0x3800_0000;
    let special = normal + 0x3800_0000;
    let subnormal = (f32::from_bits(normal + 0x0080_0000) - f32::from_bits(0x3880_0000)).to_bits();
    let bits = if exponent == 0x0f80_0000 {
        special
    } else if exponent == 0 {
        subnormal
    } else {
        normal
    };
    f32::from_bits(bits | (u32::from(value & 0x8000) << 16))
}

#[inline(always)]
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 0xff {
        let payload = if mantissa == 0 {
            0
        } else {
            0x0200 | (mantissa >> 13) as u16
        };
        return sign | 0x7c00 | payload;
    }
    let unbiased = exponent - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased >= -14 {
        // Normal half: round the 13 dropped mantissa bits to nearest even.
        let half = (((unbiased + 15) as u32) << 10) | (mantissa >> 13);
        let dropped = mantissa & 0x1fff;
        let round_up = dropped > 0x1000 || (dropped == 0x1000 && half & 1 == 1);
        return sign | (half + u32::from(round_up)) as u16;
    }
    if unbiased < -25 {
        return sign;
    }
    // Subnormal half: the implicit bit joins the mantissa.
    let full = mantissa | 0x0080_0000;
    let shift = (-unbiased - 14 + 13) as u32;
    let half = full >> shift;
    let dropped = full & ((1 << shift) - 1);
    let midpoint = 1 << (shift - 1);
    let round_up = dropped > midpoint || (dropped == midpoint && half & 1 == 1);
    sign | (half + u32::from(round_up)) as u16
}
