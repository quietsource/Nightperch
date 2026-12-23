//! Read-only prediction over the authoritative kernel and schedule structures.
//! Model implementations supply immutable target rules and service facts.
//! The traversal has no native compiler, executor, or artifact handle input.

use crate::*;
use seismic_ir::kernel::{ops::ClosedOpView, Kernel};
use seismic_ir::physical_target::{KernelEmissionLayout, PhysicalDialect};
use seismic_ir::schedule::Launch;
use seismic_ir::storage::LaunchLocalLayout;
use seismic_lang::expr::ExprArena;

/// Pure backend analytical vocabulary. It declares the complete backend service
/// set and exhaustive cost transfer without owning device observations.
pub trait AnalyticalService: Copy + Send + Sync + 'static {
    const ALL: &'static [Self];
    fn stable_name(self) -> &'static str;
    /// The service class this service is defined under in a profile.
    fn class(self) -> ServiceClassId {
        ServiceClassId::new(self.stable_name())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnalyticalServiceState {
    Available,
    Unsupported { reason: &'static str },
}

/// Declares a finite analytical service vocabulary from one variant list.
/// The enum, exhaustive `ALL`, and semantic identity match are generated from
/// the same input so no variant can be omitted from profile certification.
#[macro_export]
macro_rules! analytical_services {
    ($vis:vis enum $name:ident { $($variant:ident => $stable_name:literal),+ $(,)? }) => {
        #[derive(Clone, Copy, PartialEq, Eq)]
        $vis enum $name { $($variant),+ }

        impl $crate::AnalyticalService for $name {
            const ALL: &'static [Self] = &[$(Self::$variant),+];

            fn stable_name(self) -> &'static str {
                match self { $(Self::$variant => $stable_name),+ }
            }
        }

    };
}

pub trait AnalyticalModelDefinition<T: PhysicalDialect>: Send + Sync + 'static {
    type Service: AnalyticalService + PartialEq;

    fn model_revision(&self) -> &'static str;

    fn service_state(
        &self,
        _device_info: &T::DeviceInfo,
        _supported_intrinsics: &std::collections::BTreeSet<seismic_lang::ids::IntrinsicId>,
        _service: Self::Service,
    ) -> AnalyticalServiceState {
        AnalyticalServiceState::Available
    }

    fn operation_cost(
        &self,
        device_info: &T::DeviceInfo,
        supported_intrinsics: &std::collections::BTreeSet<seismic_lang::ids::IntrinsicId>,
        arena: &mut ExprArena,
        kernel: &Kernel<T>,
        emission: &KernelEmissionLayout,
        launch: &Launch<T>,
        locals: &LaunchLocalLayout,
        op: ClosedOpView<'_, T>,
    ) -> Result<OperationCost<Self::Service>, ModelLimitation>;
}

pub trait ExecutionModel<B: PhysicalDialect>: ServiceModel {
    fn emission_layout(&self, kernel: &Kernel<B>) -> KernelEmissionLayout;
    /// Exhaustive analytical cost for one authoritative closed operation.
    /// Implementations may use only the immutable model and supplied IR
    /// views. The return type cannot represent an accidentally empty cost.
    fn operation_cost(
        &self,
        arena: &mut ExprArena,
        kernel: &Kernel<B>,
        emission: &KernelEmissionLayout,
        launch: &Launch<B>,
        locals: &LaunchLocalLayout,
        op: ClosedOpView<'_, B>,
    ) -> Result<OperationCost<ServiceClassId>, ModelLimitation>;
}

pub fn estimate<B: PhysicalDialect, M: ExecutionModel<B> + ?Sized>(
    profile: &M,
    arena: &mut ExprArena,
    executable: seismic_ir::execution::ClosedExecutionView<'_, B>,
) -> Result<TotalPerformanceModel, ModelLimitation> {
    type EvidenceCache = std::collections::HashMap<ServiceClassId, std::sync::Arc<FactProvenance>>;

    fn fold_durations(
        arena: &mut ExprArena,
        mut durations: Vec<seismic_lang::expr::DurationExpr>,
    ) -> seismic_lang::expr::DurationExpr {
        if durations.is_empty() {
            return arena.duration(&[]);
        }
        while durations.len() > 1 {
            let mut next = Vec::with_capacity(durations.len().div_ceil(2));
            let mut iter = durations.into_iter();
            while let Some(left) = iter.next() {
                if let Some(right) = iter.next() {
                    next.push(arena.duration_add(left, right));
                } else {
                    next.push(left);
                }
            }
            durations = next;
        }
        durations.pop().unwrap()
    }

    #[derive(Clone)]
    struct Fragment {
        duration: seismic_lang::expr::DurationExpr,
        contributions: Vec<ModeledContribution>,
    }

    impl Fragment {
        fn service<M: ServiceModel + ?Sized>(
            profile: &M,
            arena: &mut ExprArena,
            evidence_cache: &mut EvidenceCache,
            service: ServiceClassId,
            units: seismic_lang::expr::NatExpr,
            mode: DemandMode,
            invocation: InvocationProvenance,
        ) -> Result<Self, ModelLimitation> {
            let evidence = evidence_cache
                .entry(service)
                .or_insert_with(|| std::sync::Arc::new(profile.service(service).provenance.clone()))
                .clone();
            let contribution = service_contribution_with_evidence(
                profile,
                arena,
                service,
                units,
                mode,
                invocation,
                evidence,
            )?;
            Ok(Self {
                duration: contribution.duration,
                contributions: vec![contribution],
            })
        }

        fn guard_evidence(&mut self, arena: &mut ExprArena, guard: seismic_lang::expr::BoolExpr) {
            let zero_units = arena.nat(0);
            let zero_duration = arena.duration(&[]);
            for contribution in &mut self.contributions {
                contribution.region.guards.push(guard);
                contribution.units = arena.nat_select(guard, contribution.units, zero_units);
                contribution.duration =
                    arena.duration_select(guard, contribution.duration, zero_duration);
            }
        }
    }

    let one = arena.nat(1);
    let mut evidence_cache = EvidenceCache::new();
    let mut launches = Vec::with_capacity(executable.launches().len());
    for (launch_ordinal, launch, local_layout, kernel) in executable.launches() {
        let emission = profile.emission_layout(kernel);
        let grid = arena.nat_product(&launch.grid);
        let workgroup = arena.nat_product(&launch.workgroup);
        let participants = arena.nat_mul(grid, workgroup);
        let invocation = InvocationProvenance::KernelLaunch {
            ordinal: launch_ordinal as u32,
        };
        let submission = Fragment::service(
            profile,
            arena,
            &mut evidence_cache,
            CoreService::Submission.class(),
            one,
            DemandMode::DependencyLatency,
            invocation,
        )?;
        let mut durations = vec![submission.duration];
        let mut contributions = submission.contributions;
        let data = kernel;
        for (block, multiplicity) in data.blocks().iter().zip(data.block_multiplicity()) {
            for op in &block.ops {
                let closed = kernel.closed_op(op, &emission);
                let cost = profile.operation_cost(
                    arena,
                    kernel,
                    &emission,
                    launch,
                    local_layout,
                    closed,
                )?;
                let demands = match cost {
                    OperationCost::Demands(demands) => Some(demands),
                    OperationCost::Elided(_) => None,
                };
                for demand in demands.into_iter().flat_map(OperationDemands::into_iter) {
                    let mut units = match demand.scope {
                        DemandScope::PerParticipant => arena.nat_mul(demand.units, participants),
                        DemandScope::PerLaunch => demand.units,
                    };
                    if let Some(multiplicity) = multiplicity {
                        units = arena.nat_mul(units, *multiplicity);
                    }
                    let contribution = Fragment::service(
                        profile,
                        arena,
                        &mut evidence_cache,
                        demand.class,
                        units,
                        demand.mode,
                        invocation,
                    )?;
                    durations.push(contribution.duration);
                    contributions.extend(contribution.contributions);
                }
            }
        }
        launches.push(Fragment {
            duration: fold_durations(arena, durations),
            contributions,
        });
    }

    fn sequence<M: ServiceModel + ?Sized>(
        profile: &M,
        arena: &mut ExprArena,
        evidence_cache: &mut EvidenceCache,
        launches: &[Fragment],
        steps: &[seismic_ir::schedule::ScheduleStep],
    ) -> Result<Fragment, ModelLimitation> {
        let one = arena.nat(1);
        let mut durations = Vec::with_capacity(steps.len());
        let mut contributions = Vec::new();
        for step in steps {
            let item = match step {
                seismic_ir::schedule::ScheduleStep::Imported { body, .. } => {
                    sequence(profile, arena, evidence_cache, launches, body)?
                }
                seismic_ir::schedule::ScheduleStep::BeginAllocationInstance { .. } => {
                    Fragment::service(
                        profile,
                        arena,
                        evidence_cache,
                        CoreService::AllocationInstance.class(),
                        one,
                        DemandMode::DependencyLatency,
                        InvocationProvenance::HostSchedule,
                    )?
                }
                seismic_ir::schedule::ScheduleStep::PublishTensor { .. }
                | seismic_ir::schedule::ScheduleStep::BindArgumentTensor { .. } => {
                    Fragment::service(
                        profile,
                        arena,
                        evidence_cache,
                        CoreService::TensorPublication.class(),
                        one,
                        DemandMode::DependencyLatency,
                        InvocationProvenance::HostSchedule,
                    )?
                }
                seismic_ir::schedule::ScheduleStep::Launch(id) => {
                    launches[id.index() as usize].clone()
                }
                seismic_ir::schedule::ScheduleStep::Copy(copy) => Fragment::service(
                    profile,
                    arena,
                    evidence_cache,
                    CoreService::Copy.class(),
                    copy.bytes,
                    DemandMode::SaturatedCapacity,
                    InvocationProvenance::HostSchedule,
                )?,
                seismic_ir::schedule::ScheduleStep::Fill(fill) => Fragment::service(
                    profile,
                    arena,
                    evidence_cache,
                    CoreService::Fill.class(),
                    fill.bytes,
                    DemandMode::SaturatedCapacity,
                    InvocationProvenance::HostSchedule,
                )?,
                seismic_ir::schedule::ScheduleStep::ScalarRead(_) => Fragment::service(
                    profile,
                    arena,
                    evidence_cache,
                    CoreService::ScalarRead.class(),
                    one,
                    DemandMode::DependencyLatency,
                    InvocationProvenance::HostSchedule,
                )?,
                seismic_ir::schedule::ScheduleStep::ScalarMove(_) => Fragment::service(
                    profile,
                    arena,
                    evidence_cache,
                    CoreService::ScalarMove.class(),
                    one,
                    DemandMode::DependencyLatency,
                    InvocationProvenance::HostSchedule,
                )?,
                seismic_ir::schedule::ScheduleStep::EvaluateHost(_) => {
                    return Err(ModelLimitation::HostQuantityWidth)
                }
                seismic_ir::schedule::ScheduleStep::Check(_) => Fragment::service(
                    profile,
                    arena,
                    evidence_cache,
                    CoreService::DataCheck.class(),
                    one,
                    DemandMode::DependencyLatency,
                    InvocationProvenance::HostSchedule,
                )?,
                seismic_ir::schedule::ScheduleStep::If {
                    condition,
                    then_steps,
                    else_steps,
                    ..
                } => {
                    let mut then_part =
                        sequence(profile, arena, evidence_cache, launches, then_steps)?;
                    let mut else_part =
                        sequence(profile, arena, evidence_cache, launches, else_steps)?;
                    let otherwise = arena.not(*condition);
                    then_part.guard_evidence(arena, *condition);
                    else_part.guard_evidence(arena, otherwise);
                    let duration =
                        arena.duration_select(*condition, then_part.duration, else_part.duration);
                    then_part.duration = duration;
                    then_part.contributions.extend(else_part.contributions);
                    then_part
                }
                seismic_ir::schedule::ScheduleStep::Repeat {
                    binder,
                    symbol,
                    start,
                    end,
                    body,
                    ..
                } => {
                    let mut body = sequence(profile, arena, evidence_cache, launches, body)?;
                    let upper = arena.nat_max(*end, *start);
                    let trips = arena.nat_sub(upper, *start);
                    let zero = arena.nat(0);
                    let one = arena.nat(1);
                    for contribution in &mut body.contributions {
                        let mut invariant_guards = Vec::new();
                        let mut binder_guards = Vec::new();
                        for guard in contribution.region.guards.drain(..) {
                            if arena
                                .free_symbols(seismic_lang::expr::AnyExpr::Bool(guard))
                                .contains(symbol)
                            {
                                binder_guards.push(guard);
                            } else {
                                invariant_guards.push(guard);
                            }
                        }
                        if !binder_guards.is_empty() {
                            let local_active = arena.all(&binder_guards);
                            let indicator = arena.nat_select(local_active, one, zero);
                            let ever = arena.nat_fold_range(
                                seismic_lang::expr::FoldOp::Max,
                                *binder,
                                *start,
                                trips,
                                indicator,
                            );
                            let ever_active =
                                arena.nat_cmp(seismic_lang::expr::CmpOp::Gt, ever, zero);
                            invariant_guards.push(ever_active);
                        }
                        contribution.region.guards = invariant_guards;

                        if arena
                            .free_symbols(seismic_lang::expr::AnyExpr::Nat(contribution.units))
                            .contains(symbol)
                        {
                            contribution.units = arena.nat_fold_range(
                                seismic_lang::expr::FoldOp::Sum,
                                *binder,
                                *start,
                                trips,
                                contribution.units,
                            );
                        } else {
                            contribution.units = arena.nat_mul(contribution.units, trips);
                        }
                        if arena
                            .free_symbols(seismic_lang::expr::AnyExpr::Duration(
                                contribution.duration,
                            ))
                            .contains(symbol)
                        {
                            contribution.duration = arena.duration_sum_range(
                                *binder,
                                *start,
                                trips,
                                contribution.duration,
                            );
                        } else {
                            contribution.duration =
                                arena.duration_scale(contribution.duration, trips);
                        }
                    }
                    if arena
                        .free_symbols(seismic_lang::expr::AnyExpr::Duration(body.duration))
                        .contains(symbol)
                    {
                        body.duration =
                            arena.duration_sum_range(*binder, *start, trips, body.duration);
                    } else {
                        body.duration = arena.duration_scale(body.duration, trips);
                    }
                    body
                }
            };
            durations.push(item.duration);
            contributions.extend(item.contributions);
        }
        Ok(Fragment {
            duration: fold_durations(arena, durations),
            contributions,
        })
    }

    let result = sequence(
        profile,
        arena,
        &mut evidence_cache,
        &launches,
        executable.schedule().steps(),
    )?;
    Ok(TotalPerformanceModel {
        estimate: result.duration,
        contributions: result.contributions,
        maximum_relative_error_basis_points: profile.maximum_relative_error_basis_points(),
    })
}
