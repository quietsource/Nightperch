//! Closed physical candidate data and allocation-choice refinement.
//!
//! Candidate definitions and resumable construction belong to CandidateDomain.
//! This module supplies the physical storage transition and immutable payload.

pub(crate) use crate::implementation::candidate::{validate_choice_declarations, PublishedResult};
pub use crate::implementation::candidate::{
    ChoiceDeclaration, ChoiceKind, ConstructedCandidate, ConstructedCandidateIdentity,
    ImplementationProvenance, PhysicalChoice,
};

use seismic_ir::construction::{
    AllocationPlan, AllocationSlotChoice, AnalyzedConstruction, StoragePlannedConstruction,
};
use seismic_ir::physical_target::PhysicalDialect;
use seismic_lang::expr::{BoolExpr, CmpOp, DecisionId, ExprArena, FiniteDomain};

/// Whether refinement should expose physical-slot reuse as a finite candidate
/// choice. Universal construction remains choice-free; optimized construction
/// explores every canonical reuse partition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum AllocationReusePolicy {
    Distinct,
    Explore,
}

/// The result of compiler-owned allocation-choice refinement. IR supplies the
/// structural facts and enforces the resulting plan; the compiler owns which
/// finite alternatives exist and how they are named. `constraints` is the
/// complete validity relation for these axes: canonical-label constraints plus
/// the mandatory incompatibility constraints returned by IR.
pub(crate) struct RefinedAllocationChoices<B: PhysicalDialect> {
    construction: StoragePlannedConstruction<B>,
    choices: Vec<(DecisionId, &'static str)>,
    constraints: Vec<BoolExpr>,
}
impl<B: PhysicalDialect> RefinedAllocationChoices<B> {
    pub(crate) fn into_parts(
        self,
    ) -> (
        StoragePlannedConstruction<B>,
        Vec<(DecisionId, &'static str)>,
        Vec<BoolExpr>,
    ) {
        (self.construction, self.choices, self.constraints)
    }
}

/// Generates the finite allocation-reuse axes for one analyzed construction,
/// then submits those choices to IR's policy-neutral storage transition.
///
/// Allocation `n` chooses a slot in `0..=n`. Slot `n` is fresh; lower slots
/// refer to slots introduced by preceding allocations. By induction this
/// represents every partition of the ordered arena allocations exactly once:
/// adding allocation `n` either joins one existing block or starts one new
/// block. IR independently contributes constraints forbidding structurally
/// incompatible allocations from selecting the same slot.
pub(crate) fn refine_allocation_choices<B: PhysicalDialect>(
    arena: &mut ExprArena,
    analyzed: AnalyzedConstruction<B>,
    policy: AllocationReusePolicy,
) -> RefinedAllocationChoices<B> {
    if policy == AllocationReusePolicy::Distinct {
        return RefinedAllocationChoices {
            construction: analyzed.apply_allocation_plan(arena, AllocationPlan::distinct()),
            choices: Vec::new(),
            constraints: Vec::new(),
        };
    }

    let allocations = analyzed.arena_allocations().to_vec();
    let mut choices = Vec::with_capacity(allocations.len());
    let mut assignments = Vec::with_capacity(allocations.len());
    for (ordinal, allocation) in allocations.into_iter().enumerate() {
        let decision = arena.decision(canonical_slot_domain(ordinal));
        choices.push((decision, "arena physical slot"));
        assignments.push(AllocationSlotChoice::new(allocation, decision));
    }
    let mut constraints = canonical_slot_constraints(arena, &choices);
    let construction = analyzed.apply_allocation_plan(arena, AllocationPlan::new(assignments));
    constraints.extend(construction.mandatory_constraints().iter().copied());
    RefinedAllocationChoices {
        construction,
        choices,
        constraints,
    }
}

fn canonical_slot_domain(ordinal: usize) -> FiniteDomain {
    let ordinal = i64::try_from(ordinal).expect("allocation ordinal exceeds decision domain");
    FiniteDomain::new((0..=ordinal).collect())
        .expect("an arena allocation always has one canonical physical slot")
}

fn canonical_slot_constraints(
    arena: &mut ExprArena,
    choices: &[(DecisionId, &'static str)],
) -> Vec<BoolExpr> {
    let Some(&(first, _)) = choices.first() else {
        return Vec::new();
    };
    let one = arena.int(1);
    let mut maximum_previous_slot = arena.decision_value(first);
    let mut constraints = Vec::with_capacity(choices.len().saturating_sub(1));
    for &(choice, _) in &choices[1..] {
        let value = arena.decision_value(choice);
        let next_canonical_slot = arena.int_add(maximum_previous_slot, one);
        constraints.push(arena.int_cmp(CmpOp::Le, value, next_canonical_slot));
        maximum_previous_slot = arena.int_max(maximum_previous_slot, value);
    }
    constraints
}
