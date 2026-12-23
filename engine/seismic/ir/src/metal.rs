//! Metal executable vocabulary and emission classification shared by native
//! rendering and prediction. This module has no Metal API dependency.

use crate::kernel::ops::{BinaryOp, LogicalTensorMap, ValueType};
use seismic_lang::{intrinsics::ReduceOp, types::DType};

/// The closed Metal intrinsic op set inside `Op::Intrinsic { op, outs, args }`.
/// Scalar operands and results travel as the op's erased `args`/`outs`;
/// matrix operands are places and travel inside the op.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MetalIntrinsic {
    /// `metal.subgroup.lane_index`: `outs[0] := thread_index_in_simdgroup`.
    LaneIndex,
    /// `metal.subgroup.shuffle`: `outs[0] := simd_shuffle(args[0], args[1])`.
    Shuffle { dtype: DType },
    /// `metal.subgroup.simd_{sum,max,min}`: `outs[0] := collective(args[0])`.
    SubgroupReduce { op: ReduceOp, dtype: DType },
    /// A genuine native `simdgroup_multiply_accumulate` implementation.
    Matrix {
        left: LogicalTensorMap,
        right: LogicalTensorMap,
        addend: Option<LogicalTensorMap>,
        into: LogicalTensorMap,
        element: DType,
        accumulator: DType,
        output: DType,
        scratch_left: LogicalTensorMap,
        scratch_right: LogicalTensorMap,
        scratch_accumulator: LogicalTensorMap,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarEmissionFamily {
    F32AddSub,
    F32Multiply,
    F32Divide,
    F32Remainder,
    F32MinMax,
    F32FusedMultiplyAdd,
    F32Comparison,
    F32ToF16,
    F16ToF32,
    F32ToBF16,
    BF16ToF32,
    F32ToInteger,
    IntegerToF32,
    NativeControl,
    NativeIntegerBit,
}

pub fn scalar_binary_emission_family(op: BinaryOp, ty: &ValueType) -> Option<ScalarEmissionFamily> {
    if matches!(ty, ValueType::Scalar(DType::F32)) {
        return Some(match op {
            BinaryOp::Add | BinaryOp::Sub => ScalarEmissionFamily::F32AddSub,
            BinaryOp::Mul => ScalarEmissionFamily::F32Multiply,
            BinaryOp::Div => ScalarEmissionFamily::F32Divide,
            BinaryOp::Rem => ScalarEmissionFamily::F32Remainder,
            BinaryOp::Min | BinaryOp::Max => ScalarEmissionFamily::F32MinMax,
        });
    }
    scalar_native_emission_family(ty)
}

pub fn scalar_fma_emission_family(ty: &ValueType) -> Option<ScalarEmissionFamily> {
    matches!(ty, ValueType::Scalar(DType::F32)).then_some(ScalarEmissionFamily::F32FusedMultiplyAdd)
}

pub fn scalar_comparison_emission_family(ty: &ValueType) -> Option<ScalarEmissionFamily> {
    if matches!(ty, ValueType::Scalar(DType::F32)) {
        Some(ScalarEmissionFamily::F32Comparison)
    } else {
        scalar_native_emission_family(ty)
    }
}

fn is_integer_value(ty: &ValueType) -> bool {
    matches!(ty, ValueType::Index) || matches!(ty, ValueType::Scalar(dtype) if dtype.is_int())
}

pub fn scalar_conversion_emission_family(
    from: &ValueType,
    to: &ValueType,
) -> Option<ScalarEmissionFamily> {
    match (from, to) {
        (ValueType::Scalar(DType::F32), ValueType::Scalar(DType::F16)) => {
            Some(ScalarEmissionFamily::F32ToF16)
        }
        (ValueType::Scalar(DType::F16), ValueType::Scalar(DType::F32)) => {
            Some(ScalarEmissionFamily::F16ToF32)
        }
        (ValueType::Scalar(DType::F32), ValueType::Scalar(DType::BF16)) => {
            Some(ScalarEmissionFamily::F32ToBF16)
        }
        (ValueType::Scalar(DType::BF16), ValueType::Scalar(DType::F32)) => {
            Some(ScalarEmissionFamily::BF16ToF32)
        }
        (ValueType::Scalar(DType::F32), destination) if is_integer_value(destination) => {
            Some(ScalarEmissionFamily::F32ToInteger)
        }
        (source, ValueType::Scalar(DType::F32)) if is_integer_value(source) => {
            Some(ScalarEmissionFamily::IntegerToF32)
        }
        _ if matches!(from, ValueType::Bool | ValueType::Scalar(DType::Bool))
            || matches!(to, ValueType::Bool | ValueType::Scalar(DType::Bool)) =>
        {
            Some(ScalarEmissionFamily::NativeControl)
        }
        _ if is_integer_value(from) && is_integer_value(to) => {
            Some(ScalarEmissionFamily::NativeIntegerBit)
        }
        _ => None,
    }
}

pub const fn scalar_control_emission_family() -> ScalarEmissionFamily {
    ScalarEmissionFamily::NativeControl
}

pub fn scalar_integer_bit_emission_family(ty: &ValueType) -> Option<ScalarEmissionFamily> {
    is_integer_value(ty).then_some(ScalarEmissionFamily::NativeIntegerBit)
}

fn scalar_native_emission_family(ty: &ValueType) -> Option<ScalarEmissionFamily> {
    if matches!(ty, ValueType::Bool | ValueType::Scalar(DType::Bool)) {
        Some(ScalarEmissionFamily::NativeControl)
    } else {
        scalar_integer_bit_emission_family(ty)
    }
}
