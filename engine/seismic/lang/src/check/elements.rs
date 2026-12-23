//! Element-parameter uses accumulated while checking one body (L11, L22).
//! A definition's uses become its `ElementDomain`, the only owner of which
//! representations each element parameter may be bound to.

use crate::checked::{
    ElementConversion, ElementDomain, ElementParameter, ElementPredicate, ElementTarget,
    ElementTerm, ElementUses,
};
use crate::types::Elem;
use std::collections::BTreeMap;

/// The uses of every element parameter of the body being checked.
#[derive(Clone, Debug, Default)]
pub(crate) struct ElementUseSet {
    uses: BTreeMap<String, ElementUses>,
    conversions: Vec<ElementConversion>,
    predicates: Vec<ElementPredicate>,
}

impl ElementUseSet {
    fn entry(&mut self, parameter: &str) -> &mut ElementUses {
        self.uses.entry(parameter.to_owned()).or_default()
    }

    /// A read of an element of a `T` tensor: its decoded value, as `f32`.
    pub(crate) fn decoded_read(&mut self, element: &Elem) {
        if let Elem::Param(parameter) = element {
            self.entry(parameter).decoded_read = true;
        }
    }

    pub(crate) fn component_read(
        &mut self,
        element: &Elem,
        component: crate::registry::QuantizedComponent,
    ) {
        if let Elem::Param(parameter) = element {
            let uses = self.entry(parameter);
            uses.component_read = true;
            uses.integer_code_read |= component.requires_integer_code();
        }
    }

    /// A same-element sub-record store, `tensor[...]` allocation, or writable
    /// intrinsic operand of `T` storage (requires `ReadWrite` dense storage).
    pub(crate) fn stored(&mut self, element: &Elem) {
        if let Elem::Param(parameter) = element {
            self.entry(parameter).stored = true;
        }
    }

    /// A scalar/elementwise float store of `T` storage (requires `ReadWrite`
    /// dense float storage: `f32`, `f16`, `bf16`).
    pub(crate) fn float_stored(&mut self, element: &Elem) {
        if let Elem::Param(parameter) = element {
            self.entry(parameter).float_stored = true;
        }
    }

    /// A `&mut` parameter, a result tensor leaf, or a store of whole trailing
    /// matrices of `T` storage (`registry::record_writable`).
    pub(crate) fn record_stored(&mut self, element: &Elem) {
        if let Elem::Param(parameter) = element {
            self.entry(parameter).record_stored = true;
        }
    }

    /// `to_owned` of a `T` view selecting part of its packing axis (L22).
    pub(crate) fn partial_copy(&mut self, element: &Elem) {
        if let Elem::Param(parameter) = element {
            self.entry(parameter).partial_copy = true;
        }
    }

    /// `repack[U = target](t)` with `t: tensor[..] source`.
    pub(crate) fn conversion(&mut self, source: &Elem, target: ElementTarget) {
        if let Elem::Param(parameter) = source {
            self.entry(parameter).conversion_source = true;
            let conversion = ElementConversion {
                source: parameter.clone(),
                target,
            };
            if !self.conversions.contains(&conversion) {
                self.conversions.push(conversion);
            }
        }
    }

    /// The uses a call imposes on the caller: every caller element parameter
    /// passed as a callee element argument takes the callee contract's uses of
    /// that argument, and the callee's conversions and element predicates are
    /// re-expressed over the caller's elements.
    pub(crate) fn call(&mut self, callee: &ElementDomain, arguments: &[(String, Elem)]) {
        let argument = |name: &str| {
            arguments
                .iter()
                .find(|(parameter, _)| parameter == name)
                .map(|(_, element)| element)
        };
        for parameter in callee.parameters() {
            let Some(Elem::Param(own)) = argument(&parameter.name) else {
                continue;
            };
            self.entry(own).merge(parameter.uses);
        }
        for conversion in callee.conversions() {
            let Some(source) = argument(&conversion.source) else {
                continue;
            };
            let target = match &conversion.target {
                ElementTarget::Concrete(representation) => ElementTarget::Concrete(*representation),
                ElementTarget::Parameter(name) => match argument(name) {
                    Some(Elem::Param(own)) => ElementTarget::Parameter(own.clone()),
                    Some(Elem::Repr(representation)) => ElementTarget::Concrete(*representation),
                    Some(Elem::Dtype(dtype)) => {
                        ElementTarget::Concrete(crate::registry::dense(*dtype))
                    }
                    None => continue,
                },
            };
            self.conversion(source, target);
        }
        // A callee element bound to a representation contributes its constant
        // recipe; one with no argument here constrains nothing of the caller's.
        let term = |term: &ElementTerm| match term {
            ElementTerm::Constant(value) => Some(ElementTerm::Constant(*value)),
            ElementTerm::Operands(name) => match argument(name)? {
                Elem::Param(own) => Some(ElementTerm::Operands(own.clone())),
                Elem::Repr(representation) => Some(ElementTerm::Constant(
                    crate::registry::representation_info(*representation)
                        .operands
                        .code(),
                )),
                Elem::Dtype(dtype) => Some(ElementTerm::Constant(
                    crate::registry::representation_info(crate::registry::dense(*dtype))
                        .operands
                        .code(),
                )),
            },
        };
        for predicate in callee.predicates() {
            let (Some(left), Some(right)) = (term(&predicate.left), term(&predicate.right)) else {
                continue;
            };
            self.predicate(ElementPredicate {
                equal: predicate.equal,
                left,
                right,
            });
        }
    }

    /// The element domain of a definition with these element parameters and
    /// its own `where` element predicates.
    pub(crate) fn domain(
        mut self,
        parameters: &[String],
        predicates: &[ElementPredicate],
    ) -> ElementDomain {
        for predicate in predicates {
            self.predicate(predicate.clone());
        }
        ElementDomain::new(
            parameters
                .iter()
                .map(|name| ElementParameter {
                    name: name.clone(),
                    uses: self.uses.get(name).copied().unwrap_or_default(),
                })
                .collect(),
            self.conversions,
            self.predicates,
        )
    }

    fn predicate(&mut self, predicate: ElementPredicate) {
        if !self.predicates.contains(&predicate) {
            self.predicates.push(predicate);
        }
    }
}
