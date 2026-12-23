// Included only in controller's test module. The production controller owns all
// proposals, compilation ordering, observations, confirmation and publication.
fn coupled_domain<'ctx>(
    device: &'ctx seismic_native_target::DeviceDescription<FakeTarget>,
    registry: &'ctx crate::target::CompilerRegistry<FakeTarget>,
) -> crate::candidate_domain::CandidateDomain<'ctx, FakeTarget> {
    use crate::refinement::{ChoiceDeclaration, ConstructedCandidate};
    use seismic_ir::construction::AllocationPlan;
    use seismic_ir::construction::Construction;
    use seismic_lang::expr::FiniteDomain;
    let (domain, _) = domain_with_optional(device, registry);
    let mut parts = domain.into_parts();
    let mut materialized = parts.materialized.into_vec();
    let original = materialized.pop().unwrap();
    materialized.truncate(1);
    let mut family = std::sync::Arc::try_unwrap(original.family)
        .unwrap()
        .test_into_parts();
    let arena = &mut parts.arena;
    let mut construction = Construction::<FakeTarget>::new(arena, vec![], false, 0);
    let vectors = seismic_ir::physical_target::VectorSupport::default();
    let kernel = construction
        .portable_kernel(arena, &(), &[], &vectors)
        .close();
    let decisions = (0..6)
        .map(|_| arena.decision(FiniteDomain::new(vec![0, 1]).unwrap()))
        .collect::<Vec<_>>();
    let mut schedule = construction.schedule(arena, 0);
    schedule.launch_sequential(kernel);
    let token = schedule.close();
    family.executable = construction
        .close(token)
        .normalize_launches(arena, u64::MAX, 64)
        .unwrap()
        .analyze_allocations()
        .apply_allocation_plan(arena, AllocationPlan::distinct())
        .finish()
        .close_execution(arena, device.local_realization(), device.kernel_abi());
    let always = arena.bool(true);
    family.choices = decisions
        .iter()
        .map(|decision| ChoiceDeclaration {
            kind: crate::refinement::ChoiceKind::WorkgroupSize,
            decision: *decision,
            meaning: "coupled axis",
            active_when: always,
        })
        .collect();
    family.identity.structure = [61; 32];
    materialized.push(crate::candidate_domain::DomainCandidate {
        construction: original.construction,
        family: std::sync::Arc::new(ConstructedCandidate::test_from_parts(family)),
        constraints: original.constraints,
        numerical: original.numerical,
    });
    parts.materialized = crate::candidate_domain::NonEmpty::new(materialized).unwrap();
    crate::candidate_domain::CandidateDomain::from_parts(parts)
}

fn coupled_latency(candidate: Option<u8>, point: usize) -> u64 {
    let Some(candidate) = candidate else {
        return 1100;
    };
    let target = [0b111111, 0b010110, 0b101001][point];
    let pairs = (0..3)
        .filter(|pair| (candidate >> (pair * 2)) & 3 == (target >> (pair * 2)) & 3)
        .count() as u64;
    1000 - pairs * 100 - if pairs == 3 { 200 } else { 0 }
}

struct CostlyCompiler(CountingCompiler);
impl NativeCompiler<FakeTarget> for CostlyCompiler {
    type Context = ();
    type Candidate = (usize, Duration);
    type Handle = usize;
    fn form(
        &self,
        context: &(),
        target: &seismic_native_target::DeviceDescription<FakeTarget>,
        kernel: &seismic_ir::kernel::Kernel<FakeTarget>,
        layout: &seismic_ir::physical_target::KernelEmissionLayout,
    ) -> Result<Self::Candidate, seismic_native_target::NativeCompilationError> {
        let started = Instant::now();
        let candidate = self.0.form(context, target, kernel, layout)?;
        std::thread::sleep(Duration::from_micros(if candidate % 3 == 0 {
            2500
        } else {
            300
        }));
        Ok((candidate, started.elapsed()))
    }
    fn reflect(
        &self,
        target: &seismic_native_target::DeviceDescription<FakeTarget>,
        kernel: &seismic_ir::kernel::Kernel<FakeTarget>,
        layout: &seismic_ir::physical_target::KernelEmissionLayout,
        candidate: Self::Candidate,
    ) -> Result<
        seismic_native_target::NativeKernelReflection<FakeTarget, usize>,
        seismic_native_target::NativeCompilationError,
    > {
        let reflection = self.0.reflect(target, kernel, layout, candidate.0)?;
        let mut metrics = reflection.metrics();
        metrics.compilation_ns = candidate.1.as_nanos() as u64;
        Ok(seismic_native_target::NativeKernelReflection::new(
            candidate.0,
            reflection.description().clone(),
            metrics,
        ))
    }
}
struct CoupledObserver {
    labels: HashMap<[u8; 32], Option<u8>>,
}
impl<H> ControlledObserver<FakeTarget, H> for CoupledObserver {
    fn environment(&mut self) -> Result<[u8; 32], ObservationError> {
        Ok([19; 32])
    }
    fn observe(
        &mut self,
        request: ObservationRequest<'_, FakeTarget, H>,
    ) -> Result<Observation, ObservationError> {
        let super::super::CaseArgument::Scalar(SymbolValue::F32(value)) = request.case.arguments[0]
        else {
            panic!("scalar case")
        };
        let point = (value.to_bits() - 1.0f32.to_bits()) as usize;
        let candidate = self.labels[&request.executable.identity().assignment];
        let setup = Instant::now();
        std::thread::sleep(Duration::from_micros(if point == 1 { 150 } else { 20 }));
        let setup_time = setup.elapsed();
        std::thread::sleep(Duration::from_micros(30 * request.protocol.trials as u64));
        Ok(Observation {
            support: Default::default(),
            samples: vec![
                Duration::from_nanos(coupled_latency(candidate, point));
                request.protocol.trials
            ],
            setup_time,
            checking_time: Duration::ZERO,
            environment: [19; 32],
        })
    }
}
