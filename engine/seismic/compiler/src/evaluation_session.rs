//! Preparation owns the structural domain and reusable executable candidates.
//! Evaluators decide retention; finalization only packages their exact policy.

use crate::candidate_domain::{CandidateCoordinate, CandidateDomain, NonEmpty};
use crate::errors::PreparationError;
use crate::evaluation::EvaluationIdentity;
use crate::executable::{ExecutableVariant, RetainedCandidate};
use crate::frozen::{freeze, CandidateContext};
use crate::implementation::{validate_universal_implementation, Implementation};
use crate::planning::{PlanningReport, SelectionPolicy};
use crate::preparation_budget::{PlanningBudget, PreparationBudget, PreparationBudgetTracker};
use crate::prepared::{InvocationContract, PreparedKernel, SelectionFunction};
use crate::realization::{
    CanonicalRealizationRequest, NativeCandidateReconciler, NativeReconciliationError,
    RealizationOutcome, Realizer, ReconciliationInput,
};
use crate::target::CompilerRegistry;
use seismic_lang::expr::compiled::CompiledPredicate;
use seismic_lang::expr::{ExprArena, PartialAssignment};
use seismic_native_target::NativeCompiler;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};

/// A stable reference into one preparation, never a native handle or a policy index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PreparedCandidateId {
    preparation: u64,
    index: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RealizationAdmission {
    Ready(PreparedCandidateId),
    Rejected(std::sync::Arc<crate::realization::CandidateRejection>),
    Pending(RealizationPending),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RealizationPending {
    /// Numerical reasoning has not established an applicable region.
    NumericalAnalysis,
    /// Optional native formation exhausted its current preparation allowance.
    NativeBudget,
}

/// Method-neutral input for compiling an evaluator's invocation decision.
/// The payload remains evaluator-owned; the guard and fixed bindings are the
/// exact admitted candidate facts produced by shared preparation.
pub(crate) struct PreparedSelection<P> {
    candidate: PreparedCandidateId,
    payload: P,
    guard: CompiledPredicate,
    fixed: PartialAssignment,
}

/// Admitted candidate operands, in selector order. Consuming this portfolio
/// keeps each candidate's identity, guard and evaluator payload together.
pub struct PreparedPortfolio<P> {
    selections: NonEmpty<PreparedSelection<P>>,
}

impl<P> PreparedPortfolio<P> {
    /// Resolve an ordinal against this exact admitted portfolio.
    pub fn index(&self, ordinal: usize) -> Option<crate::prepared::CandidateIndex> {
        (ordinal < self.selections.len())
            .then(|| crate::prepared::CandidateIndex::from_usize(ordinal))
    }

    pub fn len(&self) -> usize {
        self.selections.len()
    }

    pub fn map_payload<Q>(
        self,
        mut map: impl FnMut(P, &PartialAssignment) -> Q,
    ) -> PreparedPortfolio<Q> {
        let selections = self
            .selections
            .into_vec()
            .into_iter()
            .map(|selection| PreparedSelection {
                candidate: selection.candidate,
                payload: map(selection.payload, &selection.fixed),
                guard: selection.guard,
                fixed: selection.fixed,
            })
            .collect();
        PreparedPortfolio {
            selections: NonEmpty::new(selections).expect("a prepared portfolio is nonempty"),
        }
    }

    pub(crate) fn into_operands(
        self,
    ) -> (
        NonEmpty<PreparedCandidateId>,
        NonEmpty<(CompiledPredicate, P)>,
    ) {
        let (candidates, values): (Vec<_>, Vec<_>) = self
            .selections
            .into_vec()
            .into_iter()
            .map(|selection| (selection.candidate, (selection.guard, selection.payload)))
            .unzip();
        (
            NonEmpty::new(candidates).expect("a prepared portfolio is nonempty"),
            NonEmpty::new(values).expect("a prepared portfolio is nonempty"),
        )
    }

}

struct ImplementationReconciler<'a, T: seismic_native_target::TargetFamily> {
    target: &'a seismic_native_target::DeviceDescription<T>,
    registry: &'a CompilerRegistry<T>,
}

impl<T: seismic_native_target::TargetFamily> NativeCandidateReconciler<T>
    for ImplementationReconciler<'_, T>
{
    type Output = Implementation<T>;

    fn reconcile(
        &mut self,
        arena: &mut ExprArena,
        input: ReconciliationInput<T>,
    ) -> Result<Self::Output, NativeReconciliationError> {
        let (family, assignment, native) = input.into_parts();
        crate::implementation::reconcile_candidate_with_descriptions(
            family,
            assignment,
            arena,
            self.target,
            self.registry,
            native,
        )
        .map_err(NativeReconciliationError::Preparation)
    }
}

struct PreparedCandidate<T: seismic_native_target::TargetFamily, H> {
    universal: bool,
    fixed: PartialAssignment,
    retained: RetainedCandidate<T>,
    executable: ExecutableVariant<T, H>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SessionPhase {
    AwaitingUniversal,
    OptionalOpen,
    OptionalBudgetExhausted,
}

pub struct EvaluationSession<'a, T, C>
where
    T: seismic_native_target::TargetFamily,
    C: NativeCompiler<T>,
{
    id: u64,
    domain: CandidateDomain<'a, T>,
    invocation: std::sync::Arc<InvocationContract>,
    device: &'a seismic_native_target::DeviceDescription<T>,
    realizer: Realizer<'a, T, C, ImplementationReconciler<'a, T>>,
    accounting: PreparationBudgetTracker,
    planning_budget: PlanningBudget,
    construction_allowance: crate::candidate_domain::ConstructionAllowance,
    candidates: Vec<PreparedCandidate<T, C::Handle>>,
    coordinates: HashMap<CandidateCoordinate, PreparedCandidateId>,
    phase: SessionPhase,
}

impl<'a, T, C> EvaluationSession<'a, T, C>
where
    T: seismic_native_target::TargetFamily,
    C: NativeCompiler<T>,
{
    pub(crate) fn from_domain(
        domain: CandidateDomain<'a, T>,
        registry: &'a CompilerRegistry<T>,
        compiler: &'a C,
        native_context: &'a C::Context,
        device: &'a seismic_native_target::DeviceDescription<T>,
        preparation_budget: &PreparationBudget,
        planning_budget: &PlanningBudget,
    ) -> Result<Self, PreparationError> {
        if domain.device_identity() != device.identity() {
            return Err(PreparationError::InvalidCandidateDomain(
                "preparation device does not match the domain".into(),
            ));
        }
        static NEXT_PREPARATION: AtomicU64 = AtomicU64::new(1);
        let invocation = std::sync::Arc::new(InvocationContract::compile(&domain));
        let id = NEXT_PREPARATION
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
                next.checked_add(1)
            })
            .expect("preparation identity space exhausted");
        Ok(Self {
            invocation,
            id,
            domain,
            device,
            realizer: Realizer::new(
                compiler,
                native_context,
                device,
                ImplementationReconciler {
                    target: device,
                    registry,
                },
            ),
            accounting: PreparationBudgetTracker::new(preparation_budget.clone()),
            planning_budget: planning_budget.clone(),
            construction_allowance: crate::candidate_domain::ConstructionAllowance {
                work_units: preparation_budget.construction_work_units,
                wall_time: preparation_budget.construction_wall_time,
            },
            candidates: Vec::new(),
            coordinates: HashMap::new(),
            phase: SessionPhase::AwaitingUniversal,
        })
    }

    /// Create the domain and its native services together. A strategy cannot
    /// substitute a different registry after construction has begun.
    pub fn new(
        entry: seismic_lang::entry::LogicalEntry,
        device: &'a seismic_native_target::DeviceDescription<T>,
        registry: &'a CompilerRegistry<T>,
        compiler: &'a C,
        native_context: &'a C::Context,
        precision: &seismic_lang::precision::PrecisionPolicy,
        preparation_budget: &PreparationBudget,
        planning_budget: &PlanningBudget,
    ) -> Result<Self, PreparationError> {
        let domain = crate::candidate_domain::construct_candidate_domain(
            entry, device, registry, precision,
        )?;
        Self::from_domain(
            domain,
            registry,
            compiler,
            native_context,
            device,
            preparation_budget,
            planning_budget,
        )
    }

    pub fn domain(&self) -> &CandidateDomain<'a, T> {
        &self.domain
    }
    pub(crate) fn domain_mut(&mut self) -> &mut CandidateDomain<'a, T> {
        &mut self.domain
    }
    /// Advance construction in this preparation's domain. The domain itself
    /// cannot be replaced independently of invocation and native ownership.
    pub fn advance(
        &mut self,
        coordinate: &crate::candidate_domain::ConstructionCoordinate,
        allowance: crate::candidate_domain::ConstructionAllowance,
    ) -> crate::candidate_domain::ConstructionAdvance {
        self.domain.advance(coordinate, allowance)
    }

    pub fn construction_allowance(&self) -> crate::candidate_domain::ConstructionAllowance {
        self.construction_allowance
    }
    pub fn search_budget(&self) -> &PlanningBudget {
        &self.planning_budget
    }

    pub fn inspect(
        &self,
        coordinate: &CandidateCoordinate,
    ) -> Result<crate::realization::NativeRequirements, PreparationError> {
        let checked = self
            .domain
            .checked_preparation_candidate(coordinate)
            .map_err(|error| {
                PreparationError::InvalidCandidateDomain(format!(
                    "invalid inspection coordinate: {error:?}"
                ))
            })?;
        let read = self
            .domain
            .read(&checked)
            .expect("candidate belongs to its domain");
        let request = CanonicalRealizationRequest::from_checked_candidate(&read);
        Ok(self.realizer.inspect(read.arena(), &request))
    }

    pub fn native_usage(&self) -> (u64, u64, bool) {
        let (code, metadata) = self.accounting.native_usage();
        (
            code,
            metadata,
            matches!(self.phase, SessionPhase::OptionalBudgetExhausted),
        )
    }

    pub fn extend_native_time(&mut self, additional: std::time::Duration) {
        self.accounting.extend_native_time(additional);
        if matches!(self.phase, SessionPhase::OptionalBudgetExhausted)
            && self.accounting.native_attempt_available()
        {
            self.phase = SessionPhase::OptionalOpen;
        }
    }

    fn record_native_formation(
        &mut self,
        is_universal: bool,
        newly_formed: seismic_native_target::NativeArtifactMetrics,
    ) -> Result<(), PreparationError> {
        let within_optional_budget = if is_universal {
            self.accounting
                .record_required_native_artifact(newly_formed)?
        } else {
            self.accounting.record_native_artifact(newly_formed)
        };
        if !within_optional_budget && matches!(self.phase, SessionPhase::OptionalOpen) {
            self.phase = SessionPhase::OptionalBudgetExhausted;
        }
        Ok(())
    }

    pub fn realize_checked(
        &mut self,
        coordinate: &CandidateCoordinate,
    ) -> Result<RealizationAdmission, PreparationError> {
        // Stable semantic equality survives independent construction. Arena
        // ownership remains a separate prerequisite, including on cache hits.
        if !self.domain.owns_coordinate(coordinate) {
            return Err(PreparationError::InvalidCandidateDomain(
                "coordinate belongs to another domain owner".into(),
            ));
        }
        if let Some(candidate) = self.coordinates.get(coordinate) {
            return Ok(RealizationAdmission::Ready(*candidate));
        }
        let checked = self
            .domain
            .checked_preparation_candidate(coordinate)
            .map_err(|error| {
                PreparationError::InvalidCandidateDomain(format!(
                    "evaluator requested an invalid coordinate: {error:?}"
                ))
            })?;
        if matches!(self.phase, SessionPhase::AwaitingUniversal) && !checked.is_universal() {
            return Err(PreparationError::InvalidCandidateDomain(
                "candidate evaluation must realize the universal coordinate first".into(),
            ));
        }
        let realization = {
            let read = self
                .domain
                .read(&checked)
                .expect("candidate belongs to its domain");
            CanonicalRealizationRequest::from_checked_candidate(&read)
        };
        let requirements = self.realizer.inspect(&self.domain.arena(), &realization);
        let needs_formation = !requirements.missing.is_empty();
        if !checked.is_universal()
            && matches!(self.phase, SessionPhase::OptionalBudgetExhausted)
            && needs_formation
        {
            return Ok(RealizationAdmission::Pending(
                RealizationPending::NativeBudget,
            ));
        }
        let attempt = self
            .realizer
            .realize(&mut self.domain.arena_mut(), realization);
        let outcome = match attempt {
            Ok(outcome) => outcome,
            Err(failure) => {
                // Earlier kernels in a multi-kernel request may already be
                // resident even though a later formation failed.
                self.record_native_formation(checked.is_universal(), failure.newly_formed)?;
                return Err(failure.error);
            }
        };
        let realized = match outcome {
            RealizationOutcome::Ready {
                candidate,
                newly_formed,
            } => {
                self.record_native_formation(checked.is_universal(), newly_formed)?;
                candidate
            }
            RealizationOutcome::Rejected {
                rejection,
                newly_formed,
            } => {
                self.record_native_formation(checked.is_universal(), newly_formed)?;
                if checked.is_universal() {
                    return Err(PreparationError::UniversalClosure(format!(
                        "native reconciliation rejected the covered implementation: {}",
                        rejection.reason()
                    )));
                }
                return Ok(RealizationAdmission::Rejected(rejection));
            }
        };

        let (precision, target_domain, constants) = self.domain.numerical_context();
        let implementation = realized.reconciled().clone();
        let fixed =
            crate::frozen::plan_assignment(&self.domain.arena(), &constants, &implementation);
        let safe_guard = {
            let mut arena = self.domain.arena_mut();
            let guard = arena.all(&[checked.constraint(), implementation.hard_constraints()]);
            arena.partial(guard, &fixed)
        };
        if checked.is_universal() {
            validate_universal_implementation(
                &implementation,
                &mut self.domain.arena_mut(),
                target_domain.predicate().node(),
                &constants,
            )?;
        }
        let compiled = {
            let arena = self.domain.arena();
            let context = CandidateContext {
                invocation: self.invocation.clone(),
                device: self.device.identity().clone(),
                arena: &arena,
                constants,
            };
            crate::executable::compile_variant(freeze(
                &context,
                implementation.clone(),
                fixed,
                safe_guard,
            ))
        };
        let admission_policy = if checked.is_universal() {
            &seismic_lang::precision::PrecisionPolicy::Exact
        } else {
            &precision
        };
        let Some(retained) =
            compiled.accept_numerically(&mut self.domain.arena_mut(), admission_policy)
        else {
            return Ok(RealizationAdmission::Pending(
                RealizationPending::NumericalAnalysis,
            ));
        };
        let reference = PreparedCandidateId {
            preparation: self.id,
            index: self.candidates.len(),
        };
        let executable =
            crate::executable::materialize_variant(&retained, self.realizer.registry(), reference);
        let fixed = compiled.fixed().clone();
        if checked.is_universal() && matches!(self.phase, SessionPhase::AwaitingUniversal) {
            self.phase = if self.accounting.native_attempt_available() {
                SessionPhase::OptionalOpen
            } else {
                SessionPhase::OptionalBudgetExhausted
            };
        }
        self.coordinates
            .entry(coordinate.clone())
            .or_insert(reference);
        self.candidates.push(PreparedCandidate {
            universal: checked.is_universal(),
            fixed,
            retained,
            executable,
        });
        Ok(RealizationAdmission::Ready(reference))
    }

    fn candidate(
        &self,
        id: PreparedCandidateId,
    ) -> Result<&PreparedCandidate<T, C::Handle>, PreparationError> {
        if id.preparation != self.id {
            return Err(PreparationError::InvalidCandidateDomain(
                "candidate belongs to a different preparation".into(),
            ));
        }
        self.candidates.get(id.index).ok_or_else(|| {
            PreparationError::InvalidCandidateDomain("unknown prepared candidate".into())
        })
    }

    pub fn executable(
        &self,
        id: PreparedCandidateId,
    ) -> Result<&ExecutableVariant<T, C::Handle>, PreparationError> {
        Ok(&self.candidate(id)?.executable)
    }

    pub fn is_admitted(
        &self,
        id: PreparedCandidateId,
        values: &seismic_lang::expr::compiled::InvocationValues,
    ) -> Result<bool, PreparationError> {
        Ok(self
            .candidate(id)?
            .retained
            .guard()
            .evaluate(values)
            .expect("closed numerical guard"))
    }

    /// Compile candidate operands into the evaluator's selection, then retain
    /// exactly that selector's operand list. This never truncates the policy.
    pub fn policy<P>(
        &self,
        retained: NonEmpty<(PreparedCandidateId, P)>,
        build_selection: impl FnOnce(&ExprArena, PreparedPortfolio<P>) -> SelectionFunction,
    ) -> Result<SelectionPolicy, PreparationError> {
        let mut selections = Vec::new();
        for (id, payload) in retained.into_vec() {
            let candidate = self.candidate(id)?;
            selections.push(PreparedSelection {
                candidate: id,
                payload,
                guard: candidate.retained.guard().clone(),
                fixed: candidate.fixed.clone(),
            });
        }
        let selection = build_selection(
            &self.domain.arena(),
            PreparedPortfolio {
                selections: NonEmpty::new(selections).unwrap(),
            },
        );
        // The selector's operands define its ordinal space. Resolve those
        // same operands against preparation-owned retained candidates; no parallel list
        // supplied by a callback can change an ordinal's meaning.
        if !self
            .candidate(
                *selection
                    .candidate_operands()
                    .first()
                    .expect("a selector has a general operand"),
            )?
            .universal
        {
            return Err(PreparationError::InvalidCandidateDomain(
                "policy must begin with the universal candidate".into(),
            ));
        }
        let mut seen = HashSet::new();
        let mut bytes = 0u64;
        for id in selection.candidate_operands().iter().copied() {
            let candidate = self.candidate(id)?;
            if !seen.insert(id) {
                return Err(PreparationError::InvalidCandidateDomain(
                    "policy contains a duplicate candidate".into(),
                ));
            }
            bytes = bytes.saturating_add(candidate.retained.retained_metadata_bytes());
        }
        bytes = bytes.saturating_add(selection.retained_metadata_bytes());
        let required = selection.candidate_operands().len() == 1;
        let limit = if required {
            self.planning_budget.required_retained_metadata_bytes
        } else {
            self.planning_budget.retained_metadata_bytes
        };
        if bytes > limit {
            return Err(PreparationError::Planning(
                crate::planning::PlanningError::BudgetExceeded {
                    resource: if required {
                        crate::planning::PlanningBudgetResource::RequiredRetainedMetadata
                    } else {
                        crate::planning::PlanningBudgetResource::RetainedMetadata
                    },
                    required: bytes,
                    limit,
                },
            ));
        }
        if !required
            && selection.candidate_operands().len() as u64
                > self.planning_budget.executable_variants
        {
            return Err(PreparationError::Planning(
                crate::planning::PlanningError::BudgetExceeded {
                    resource: crate::planning::PlanningBudgetResource::ExecutableVariants,
                    required: selection.candidate_operands().len() as u64,
                    limit: self.planning_budget.executable_variants,
                },
            ));
        }
        Ok(SelectionPolicy {
            selection_function: selection,
        })
    }

    /// Reports the native storage of this preparation's exact policy operands.
    pub fn retained_native_sizes(
        &self,
        policy: &SelectionPolicy,
    ) -> Result<(u64, u64), PreparationError> {
        let candidates = policy
            .candidate_ids()
            .iter()
            .map(|id| self.candidate(*id))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(self.realizer.registry().retained_sizes(
            candidates
                .iter()
                .flat_map(|candidate| candidate.retained.native_instances()),
        ))
    }

    /// Packages existing executable bodies and handles. Preparation remains usable.
    pub(crate) fn finalize(
        &self,
        policy: SelectionPolicy,
        evaluation: EvaluationIdentity,
        mut report: PlanningReport,
    ) -> Result<PreparedKernel<T, C::Handle>, PreparationError> {
        if evaluation.device() != self.device.identity() {
            return Err(PreparationError::InvalidCandidateDomain(
                "result evaluation belongs to a different device".into(),
            ));
        }
        let mut variants = Vec::new();
        let mut bytes = policy.selection_function.retained_metadata_bytes();
        for id in policy.candidate_ids() {
            let retained = &self.candidate(*id)?.retained;
            bytes = bytes.saturating_add(retained.retained_metadata_bytes());
            variants.push(crate::executable::materialize_variant(
                retained,
                self.realizer.registry(),
                *id,
            ));
        }
        report.budget.executable_variants = variants.len() as u64;
        report.budget.retained_metadata_bytes = bytes;
        Ok(PreparedKernel::prepare(
            self.domain.semantic_event_manifest().clone(),
            self.device.identity().clone(),
            evaluation,
            self.invocation.clone(),
            policy.selection_function,
            NonEmpty::new(variants).unwrap(),
            report,
        ))
    }
}
