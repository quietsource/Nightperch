//! Host access to the scalar conversions and comparisons of the language.
//!
//! Conversions use the owning recipe or literal quantizer (memoized for finite
//! payload domains), so host code
//! (registries, runtime binding, comparison) never carries a second formula for
//! narrow floating formats. Bits are the dtype's payload in the low bits of the
//! word; these host conversions cover the 32-bit dtypes, never U64.
use super::*;

/// The payload of `bits` of `from` converted by the source cast to `to`.
pub fn convert_bits(from: DType, to: DType, bits: u32) -> u32 {
    let recipe = scalar_recipe(ScalarOp::Cast(to), &[from]);
    assert!(from != DType::U64 && to != DType::U64, "32-bit payload conversion");
    evaluate(recipe, &[ReferenceScalar::from_bits(from, bits.into())])
        .expect("casts have no failures")
        .bits() as u32
}

/// Round-to-nearest-even quantization of an exact F64 value to a floating dtype.
pub fn quantize(dtype: DType, value: f64) -> u32 {
    float_literal(dtype, value).bits() as u32
}

/// The exact value of floating payload `bits`. Every NaN payload maps to NaN.
pub fn exact_f64(dtype: DType, bits: u32) -> f64 {
    use std::sync::OnceLock;
    static F16_VALUES: OnceLock<Box<[f64]>> = OnceLock::new();
    static BF16_VALUES: OnceLock<Box<[f64]>> = OnceLock::new();
    // F32 -> F32 is bit-preserving; every finite F32 is exactly representable
    // in F64. Narrow payloads have a small finite domain. Evaluate their owning
    // cast recipe once per payload, rather than interpreting it per comparison.
    let table = match dtype {
        DType::F32 => return f64::from(f32::from_bits(bits)),
        DType::F16 => &F16_VALUES,
        DType::BF16 => &BF16_VALUES,
        _ => panic!("exact value of a non-floating dtype"),
    };
    table.get_or_init(|| {
        let recipe = scalar_recipe(ScalarOp::Cast(DType::F32), &[dtype]);
        (0..=u16::MAX)
            .map(|bits| {
                let widened = evaluate(
                    recipe,
                    &[ReferenceScalar::from_bits(dtype, u64::from(bits))],
                )
                .expect("casts have no failures")
                .bits() as u32;
                f64::from(f32::from_bits(widened))
            })
            .collect()
    })[bits as u16 as usize]
}

/// The source comparison of two payloads of `dtype`.
pub fn compare_bits(op: CmpOp, dtype: DType, a: u32, b: u32) -> bool {
    let source = match op {
        CmpOp::Eq => ast::BinaryOp::Eq,
        CmpOp::Ne => ast::BinaryOp::Ne,
        CmpOp::Lt => ast::BinaryOp::Lt,
        CmpOp::Le => ast::BinaryOp::Le,
        CmpOp::Gt => ast::BinaryOp::Gt,
        CmpOp::Ge => ast::BinaryOp::Ge,
    };
    let recipe = scalar_recipe(ScalarOp::Binary(source), &[dtype, dtype]);
    let inputs = [
        ReferenceScalar::from_bits(dtype, a.into()),
        ReferenceScalar::from_bits(dtype, b.into()),
    ];
    match evaluate(recipe, &inputs).expect("comparisons have no failures") {
        ReferenceScalar::Bool(result) => result,
        other => panic!("comparison produced {other:?}"),
    }
}

/// The canonical NaN payload every recipe produces for a floating dtype.
pub fn canonical_nan(dtype: DType) -> u32 {
    quantize(dtype, f64::NAN)
}
