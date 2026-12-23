//! Decide which region-local pure tensor values need no physical storage.
//! This consumes the checked dependency/effect graph. It does not rewrite the
//! invocation domain or infer that unrelated places cannot alias.
use super::*;
pub(super) fn values(function: &SemanticFunction) -> BTreeSet<SemanticValueId> {
    let mut computed = BTreeSet::new();
    let mut regions = vec![function.root()];
    while let Some(region) = regions.pop() {
        for (_, node) in function.nodes(region) {
            let output = match node.view() {
                SemanticNodeView::Elementwise {
                    primitive,
                    inputs,
                    output,
                } if total_elementwise(function, primitive, inputs) => Some(output),
                SemanticNodeView::View {
                    transform, output, ..
                } if !matches!(transform, ViewTransform::Plane { .. }) => Some(output),
                SemanticNodeView::If {
                    then, otherwise, ..
                } => {
                    regions.extend([then, otherwise]);
                    None
                }
                SemanticNodeView::Loop { body, .. } => {
                    regions.push(body);
                    None
                }
                _ => None,
            };
            if let Some(output) = output {
                if matches!(&function.value(output).ty, SemanticType::Tensor(tensor)
                    if matches!(registry::representation_info(tensor.representation).kind, RepresentationKind::Dense(_)))
                {
                    computed.insert(output);
                }
            }
        }
    }
    computed
}

/// Failure is part of executing the definition, even if its result is unused.
/// Only a recipe with no failure continuation may move into a later consumer.
fn total_elementwise(
    function: &SemanticFunction,
    primitive: &PrimitiveId,
    inputs: &[SemanticValueId],
) -> bool {
    match primitive {
        PrimitiveId::Constant(_) | PrimitiveId::Select => true,
        _ => source_scalar::recipe(function, primitive, inputs)
            .is_some_and(|recipe| recipe.failures().is_empty()),
    }
}
