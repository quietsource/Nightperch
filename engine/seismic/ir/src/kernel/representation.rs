//! Instantiation of the registry's existing decode sequence before kernel closure.
//! Field extraction is a physical read; all numerical steps use scalar recipes.
use super::internals::{PlaceEntry, PortableBuilder, PortableValue};
use super::ops::{BinaryOp, UnaryOp, ValueType};
use crate::physical_target::PhysicalDialect;
use seismic_lang::reference_math;
use seismic_lang::registry;
use seismic_lang::types::DType;

pub(super) fn read<B: PhysicalDialect>(
    builder: &mut PortableBuilder<'_, B>,
    place: PlaceEntry,
    indices: &[PortableValue],
) -> PortableValue {
    read_component(builder, place, indices, None)
}

pub(super) fn read_component<B: PhysicalDialect>(
    builder: &mut PortableBuilder<'_, B>,
    place: PlaceEntry,
    indices: &[PortableValue],
    component: Option<registry::QuantizedComponent>,
) -> PortableValue {
    let info = registry::representation_info(place.representation);
    let recipe = registry::decode_recipe(place.representation, info.decoded)
        .expect("registered packed representation has a decode sequence");
    let target = recipe
        .target(component)
        .expect("checked representation supports role");
    let Ok(value) = recipe.decode(
        &mut Lowering {
            builder,
            place,
            indices,
        },
        target,
    );
    value
}

/// A decode's IR: plane reads are physical reads of `place` at `indices`;
/// every numerical step is a scalar recipe or a primitive op.
struct Lowering<'b, 'p, 'i, B: PhysicalDialect> {
    builder: &'b mut PortableBuilder<'p, B>,
    place: PlaceEntry,
    indices: &'i [PortableValue],
}

impl<B: PhysicalDialect> registry::DecodeDomain for Lowering<'_, '_, '_, B> {
    type Value = PortableValue;
    type Error = std::convert::Infallible;

    fn dtype(value: &PortableValue) -> Option<DType> {
        match value.ty {
            ValueType::Scalar(dtype) => Some(dtype),
            other => panic!("a decode step lowered to a value of type {other:?}"),
        }
    }

    fn read_plane_field(
        &mut self,
        plane: &registry::PlaneSchema,
        field: u32,
    ) -> Result<PortableValue, Self::Error> {
        Ok(self
            .builder
            .read_plane_field(self.place, self.indices, plane.ordinal, field))
    }

    fn read_plane_lane(
        &mut self,
        plane: &registry::PlaneSchema,
    ) -> Result<PortableValue, Self::Error> {
        Ok(self
            .builder
            .read_plane_lane(self.place, self.indices, plane.ordinal))
    }

    fn interpret_code(
        &mut self,
        raw: &PortableValue,
        _: u32,
        bits: u32,
        interpretation: &registry::CodeInterpretation,
    ) -> Result<PortableValue, Self::Error> {
        let scalar = reference_math::code_recipe(interpretation, bits);
        Ok(super::reference_math::expand_total_recipe(
            self.builder,
            &scalar,
            &[*raw],
        ))
    }

    fn signed_code(
        &mut self,
        code: &PortableValue,
        raw: &PortableValue,
        bit: u32,
    ) -> Result<PortableValue, Self::Error> {
        let scalar = reference_math::signed_code_recipe(bit);
        Ok(super::reference_math::expand_total_recipe(
            self.builder,
            &scalar,
            &[*code, *raw],
        ))
    }

    fn interpret_grid_code(
        &mut self,
        raw: &PortableValue,
        lane: &PortableValue,
        grid: &'static registry::GridCodes,
    ) -> Result<PortableValue, Self::Error> {
        let scalar = reference_math::grid_code_recipe(grid);
        Ok(super::reference_math::expand_total_recipe(
            self.builder,
            &scalar,
            &[*raw, *lane],
        ))
    }

    fn decode_float_code(
        &mut self,
        raw: &PortableValue,
        format: registry::FloatCodeFormat,
    ) -> Result<PortableValue, Self::Error> {
        let scalar = reference_math::float_code_recipe(format);
        Ok(super::reference_math::expand_total_recipe(
            self.builder,
            &scalar,
            &[*raw],
        ))
    }

    fn convert_to_f32(
        &mut self,
        from: &PortableValue,
        _: DType,
    ) -> Result<PortableValue, Self::Error> {
        Ok(self.builder.cast(*from, ValueType::Scalar(DType::F32)))
    }

    fn constant(
        &mut self,
        value: reference_math::ReferenceScalar,
    ) -> Result<PortableValue, Self::Error> {
        Ok(self.builder.constant(
            super::ops::ConstantValue::from_scalar(value),
            ValueType::Scalar(value.dtype()),
        ))
    }

    fn multiply(
        &mut self,
        left: &PortableValue,
        right: &PortableValue,
    ) -> Result<PortableValue, Self::Error> {
        Ok(self.builder.binary(BinaryOp::Mul, *left, *right))
    }

    fn negate(&mut self, from: &PortableValue) -> Result<PortableValue, Self::Error> {
        Ok(self.builder.unary(UnaryOp::Neg, *from))
    }

    fn multiply_add(
        &mut self,
        factor: &PortableValue,
        multiplicand: &PortableValue,
        addend: &PortableValue,
    ) -> Result<PortableValue, Self::Error> {
        Ok(self.builder.fma(*factor, *multiplicand, *addend))
    }

    fn cast(
        &mut self,
        from: &PortableValue,
        _: DType,
        to: DType,
    ) -> Result<PortableValue, Self::Error> {
        Ok(self.builder.cast(*from, ValueType::Scalar(to)))
    }
}
