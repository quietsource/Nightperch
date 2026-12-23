//! Feedback owns its sparse populations and all search decisions. Preparation
//! remains the authority for candidates, numerical admission and finalization.
use super::confirmation::{Arm, Comparison, Verdict};
use super::evolution::{finite_coordinates, fresh_in_family, propose, Operator, Random};
use super::invocation::{Navigator, Point};
use super::scheduling::{
    affordable_sweep, order_cost, FormationCosts, IntentWindow, Lane, Ledger, ObservedCost,
};
use super::statistics::median;
use super::{
    ControlledObserver, FeedbackCosts, FeedbackError, FeedbackOptions, Observation,
    ObservationCase, ObservationError, ObservationProtocol, ObservationRequest,
};
use crate::candidate_domain::{CandidateCoordinate, CandidatePoint, NonEmpty};
use crate::errors::PreparationError;
use crate::evaluation::{CandidateEvaluator, EvaluationIdentity, EvaluationProvenance};
use crate::evaluation_session::{EvaluationSession, PreparedCandidateId, RealizationAdmission};
use crate::planning::{
    OptimizationCompletion, PlanningBudgetReport, PlanningLimit, PlanningReport, SelectionPolicy,
};
use crate::prepared::{CandidateIndex, SelectionFunction};
use seismic_native_target::{NativeCompiler, TargetFamily};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet, VecDeque};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Default)]
pub struct FeedbackReport {
    pub elapsed: Duration,
    pub evaluation_fingerprint: [u8; 32],
    pub measurement_environment: Option<[u8; 32]>,
    pub costs: FeedbackCosts,
    pub attempted_points: usize,
    pub measured_points: usize,
    pub content_dependent_observations: u64,
    pub prepared_candidates: usize,
    pub native_code_bytes: u64,
    pub native_metadata_bytes: u64,
    pub retained_native_code_bytes: u64,
    pub retained_native_metadata_bytes: u64,
    pub native_budget_exhausted: bool,
    pub retained_variants: u64,
    pub retained_metadata_bytes: u64,
    pub native_hits: u64,
    pub native_misses: u64,
    pub confirmation_events: u64,
    pub confirmed_points: usize,
    pub environment_changes: u64,
    pub deferred_cases: u64,
    pub unresolved_witness_searches: u64,
    pub navigation_resource_limited: bool,
    pub inconclusive_comparisons: u64,
    pub shared_setup_batches: u64,
    pub enumerated_screens: u64,
    /// Preparation attempts left pending by unresolved numerical applicability.
    pub numerical_pending_attempts: u64,
    pub construction_work_units: u64,
    pub construction_pending_paths: usize,
    pub initialization_pending_paths: usize,
}

impl FeedbackReport {
    pub fn timing_endpoint(&self) -> &'static str {
        "resident complete-entry submission through native completion; setup, reset and checks excluded"
    }
    pub fn confidence_assumptions(&self) -> &'static str {
        "independent identically distributed timings within each fixed arm/event; randomized interleaving does not prove stationarity"
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CandidateState {
    Unprepared,
    Prepared(PreparedCandidateId),
    Rejected,
}

impl CandidateState {
    fn executable(self) -> Option<PreparedCandidateId> {
        match self {
            Self::Prepared(executable) => Some(executable),
            Self::Unprepared | Self::Rejected => None,
        }
    }

    fn is_prepared(self) -> bool {
        matches!(self, Self::Prepared(_))
    }

    fn is_rejected(self) -> bool {
        matches!(self, Self::Rejected)
    }
}

struct Candidate {
    coordinate: CandidateCoordinate,
    state: CandidateState,
}

impl Candidate {
    fn new(coordinate: CandidateCoordinate) -> Self {
        Self {
            coordinate,
            state: CandidateState::Unprepared,
        }
    }

    fn executable(&self) -> Option<PreparedCandidateId> {
        self.state.executable()
    }

    fn is_prepared(&self) -> bool {
        self.state.is_prepared()
    }

    fn is_rejected(&self) -> bool {
        self.state.is_rejected()
    }
}

enum ExperimentOutcome {
    Measured(Observation),
    Inapplicable,
    Deferred,
}

enum ConfirmationStage {
    Active { stage: u32 },
    Queued,
    Idle,
}

enum NextPromotion {
    Resume(Promotion),
    Start { incumbent: usize, challenger: usize },
}

struct PointPopulation {
    point: Point,
    cases: [ObservationCase; 2],
    incumbent: usize,
    screens: HashMap<usize, f64>,
    attempted: HashSet<usize>,
    deferred: HashSet<usize>,
    refinement_deferred: bool,
    refinement_visits: u64,
    pending: VecDeque<usize>,
    comparison: Option<Promotion>,
    cost: ObservedCost,
    confirmation_cost: ObservedCost,
}
impl PointPopulation {
    fn new(point: Point, cases: [ObservationCase; 2]) -> Self {
        Self {
            point,
            cases,
            incumbent: 0,
            screens: HashMap::new(),
            attempted: HashSet::new(),
            deferred: HashSet::new(),
            refinement_deferred: false,
            refinement_visits: 0,
            pending: VecDeque::new(),
            comparison: None,
            cost: ObservedCost::default(),
            confirmation_cost: ObservedCost::default(),
        }
    }

    fn confirmation_stage(&self) -> ConfirmationStage {
        if let Some(promotion) = &self.comparison {
            ConfirmationStage::Active {
                stage: promotion.comparison.stage(),
            }
        } else if !self.pending.is_empty() {
            ConfirmationStage::Queued
        } else {
            ConfirmationStage::Idle
        }
    }

    fn has_confirmation_work(&self) -> bool {
        !matches!(self.confirmation_stage(), ConfirmationStage::Idle)
    }

    fn next_stage_cost(&self) -> Option<Duration> {
        if self.has_confirmation_work() {
            self.confirmation_cost.admission()
        } else {
            self.cost.admission()
        }
    }

    fn next_promotion(&mut self) -> Option<NextPromotion> {
        if let Some(promotion) = self.comparison.take() {
            Some(NextPromotion::Resume(promotion))
        } else {
            self.pending
                .pop_front()
                .map(|challenger| NextPromotion::Start {
                    incumbent: self.incumbent,
                    challenger,
                })
        }
    }

    fn park_promotion(&mut self, promotion: Promotion) {
        debug_assert!(self.comparison.is_none());
        self.comparison = Some(promotion);
    }

    fn defer_promotion(&mut self, promotion: Promotion) {
        self.refinement_deferred = true;
        self.park_promotion(promotion);
    }

    fn record_screen(&mut self, candidate: usize, score: f64) {
        self.screens.insert(candidate, score);
        if self
            .screens
            .get(&self.incumbent)
            .is_some_and(|incumbent| score < *incumbent)
        {
            self.pending.push_back(candidate);
        }
        self.retain_donors();
    }

    fn promote(&mut self, challenger: usize) {
        self.incumbent = challenger;
        self.pending.clear();
        self.retain_donors();
    }

    fn reset_for_environment(&mut self) {
        self.incumbent = 0;
        self.screens.clear();
        self.attempted.clear();
        self.deferred.clear();
        self.refinement_deferred = false;
        self.pending.clear();
        self.comparison = None;
    }

    fn best_pending_gain(&self) -> f64 {
        self.screens
            .get(&self.incumbent)
            .map(|incumbent| {
                self.pending
                    .iter()
                    .filter_map(|candidate| self.screens.get(candidate))
                    .map(|score| (incumbent - score) / incumbent.max(f64::MIN_POSITIVE))
                    .fold(0.0_f64, f64::max)
            })
            .unwrap_or(0.0)
    }

    fn retain_donors(&mut self) {
        let mut protected = HashSet::from([0, self.incumbent]);
        if let Some(comparison) = &self.comparison {
            protected.extend([comparison.incumbent, comparison.challenger]);
        }
        let mut scores = self
            .screens
            .iter()
            .map(|(candidate, score)| (*candidate, *score))
            .collect::<Vec<_>>();
        scores.sort_by(|(a, x), (b, y)| x.total_cmp(y).then(a.cmp(b)));
        for (candidate, _) in scores {
            if protected.len() >= 8 {
                break;
            }
            protected.insert(candidate);
        }
        self.screens
            .retain(|candidate, _| protected.contains(candidate));
        self.pending
            .retain(|candidate| self.screens.contains_key(candidate));
    }
}

struct Promotion {
    incumbent: usize,
    challenger: usize,
    case: usize,
    comparison: Comparison,
}

pub(crate) struct FeedbackEvaluator<O> {
    observer: O,
    construction: crate::evaluation::construction::ConstructionTraversal,
    construction_allowance: crate::candidate_domain::ConstructionAllowance,
    options: FeedbackOptions,
    navigator: Navigator,
    random: Random,
    ledger: Ledger,
    candidates: Vec<Candidate>,
    coordinates: HashMap<CandidateCoordinate, usize>,
    points: Vec<PointPopulation>,
    point_cursor: usize,
    refinement_round: Vec<usize>,
    fresh_point: bool,
    discovery_window: IntentWindow<(usize, usize)>,
    formation_costs: FormationCosts,
    finite_candidates: Option<Vec<CandidateCoordinate>>,
    next_operator: usize,
    family_cursor: usize,
    next_event: u64,
    environment: Option<[u8; 32]>,
    evidence: Sha256,
    report: FeedbackReport,
}

impl<O> FeedbackEvaluator<O> {
    pub(crate) fn new<T: TargetFamily, C: NativeCompiler<T>>(
        session: &EvaluationSession<'_, T, C>,
        observer: O,
        options: FeedbackOptions,
        started: Instant,
    ) -> Result<Self, PreparationError> {
        if options.archive_points == 0
            || options.archive_candidates == 0
            || options.experiment_memory_bytes == 0
            || options.reference_work_limit == 0
        {
            return Err(PreparationError::Feedback(FeedbackError::InvalidOptions(
                "archive and experiment resource limits must be positive".into(),
            )));
        }
        let navigator = Navigator::new(
            session.domain(),
            options.optimize_for.as_ref(),
            options.archive_points.saturating_mul(128),
        )
        .map_err(|error| PreparationError::Feedback(FeedbackError::InvalidOptions(error)))?;
        let mut ledger = Ledger::new(started, options.search_time);
        ledger.costs.domain = started.elapsed();
        let mut evidence = Sha256::new();
        evidence.update(b"seismic-feedback-evidence-v1");
        evidence.update(super::EvaluationMethod::Feedback(options.clone()).fingerprint());
        Ok(Self {
            observer,
            construction: crate::evaluation::construction::ConstructionTraversal::new(
                session.domain(),
            ),
            construction_allowance: session.construction_allowance(),
            random: Random(options.seed),
            options: options.clone(),
            navigator,
            ledger,
            candidates: Vec::new(),
            coordinates: HashMap::new(),
            points: Vec::new(),
            point_cursor: 0,
            refinement_round: Vec::new(),
            fresh_point: true,
            discovery_window: IntentWindow::default(),
            formation_costs: FormationCosts::default(),
            finite_candidates: None,
            next_operator: 0,
            family_cursor: 0,
            next_event: 0,
            environment: None,
            evidence,
            report: FeedbackReport::default(),
        })
    }

    pub(crate) fn resume(&mut self, additional: Duration) {
        self.ledger.resume(additional);
        self.refinement_round.clear();
        self.discovery_window.resume();
        for point in &mut self.points {
            point.deferred.clear();
            point.refinement_deferred = false;
        }
    }
    pub(crate) fn finalized(
        &mut self,
        elapsed: Duration,
        planning_report: Option<&PlanningReport>,
    ) {
        self.ledger.published(elapsed);
        self.report.costs = self.ledger.costs.clone();
        if let Some(planning_report) = planning_report {
            self.report.retained_variants = planning_report.budget.executable_variants;
            self.report.retained_metadata_bytes = planning_report.budget.retained_metadata_bytes;
        }
    }

    pub(crate) fn suspend(&mut self) {
        self.ledger.suspend();
        self.report.elapsed = self.ledger.elapsed();
        self.report.navigation_resource_limited = self.navigator.resource_limited;
    }

    pub(crate) fn report(&self) -> &FeedbackReport {
        &self.report
    }

    fn add_candidate(&mut self, coordinate: CandidateCoordinate) -> Option<usize> {
        if let Some(index) = self.coordinates.get(&coordinate) {
            return Some(*index);
        }
        if self.candidates.len() == self.options.archive_candidates {
            return None;
        }
        let index = self.candidates.len();
        self.coordinates.insert(coordinate.clone(), index);
        self.candidates.push(Candidate::new(coordinate));
        Some(index)
    }

    fn prepare<T: TargetFamily, C: NativeCompiler<T>>(
        &mut self,
        session: &mut EvaluationSession<'_, T, C>,
        index: usize,
    ) -> Result<CandidateState, PreparationError> {
        let candidate = &mut self.candidates[index];
        match candidate.state {
            CandidateState::Prepared(_) | CandidateState::Rejected => return Ok(candidate.state),
            CandidateState::Unprepared => {}
        }
        let start = Instant::now();
        let requirements = session.inspect(&candidate.coordinate)?;
        self.report.native_hits +=
            (requirements.required.len() - requirements.missing.len()) as u64;
        self.report.native_misses += requirements.missing.len() as u64;
        let admitted = session.realize_checked(&candidate.coordinate)?;
        let elapsed = start.elapsed();
        self.ledger.costs.native_and_executable += elapsed;
        self.formation_costs.record(&requirements.missing, elapsed);
        match admitted {
            RealizationAdmission::Ready(executable) => {
                candidate.state = CandidateState::Prepared(executable);
            }
            RealizationAdmission::Rejected(_) => {
                candidate.state = CandidateState::Rejected;
            }
            RealizationAdmission::Pending(
                crate::evaluation::RealizationPending::NumericalAnalysis,
            ) => {
                self.report.numerical_pending_attempts += 1;
            }
            RealizationAdmission::Pending(crate::evaluation::RealizationPending::NativeBudget) => {}
        }
        Ok(candidate.state)
    }

    fn observe<T: TargetFamily, C: NativeCompiler<T>>(
        &mut self,
        session: &mut EvaluationSession<'_, T, C>,
        point: usize,
        candidate: usize,
        case: usize,
        protocol: ObservationProtocol,
    ) -> Result<ExperimentOutcome, PreparationError>
    where
        O: ControlledObserver<T, C::Handle>,
    {
        if self.candidates[candidate].is_rejected()
            || !session
                .domain()
                .contains(&CandidatePoint::new(
                    self.candidates[candidate].coordinate.clone(),
                    self.points[point].cases[case].values.clone(),
                ))
                .unwrap_or(false)
        {
            return Ok(ExperimentOutcome::Inapplicable);
        }
        let observation_cost = if protocol.trials == ObservationProtocol::SCREEN.trials {
            self.points[point].cost.admission()
        } else {
            self.points[point].confirmation_cost.admission()
        };
        let formation_cost = if self.candidates[candidate].is_prepared() {
            Some(Duration::ZERO)
        } else {
            let requirements = session.inspect(&self.candidates[candidate].coordinate)?;
            self.formation_costs.estimate(&requirements.missing, true)
        };
        if !self.ledger.allows(observation_cost)
            || !self.ledger.allows(formation_cost)
            || !self.ledger.allows(
                observation_cost
                    .zip(formation_cost)
                    .map(|(a, b)| a.saturating_add(b)),
            )
        {
            return Ok(ExperimentOutcome::Deferred);
        }
        let executable = match self.prepare(session, candidate)? {
            CandidateState::Prepared(executable) => executable,
            CandidateState::Rejected => return Ok(ExperimentOutcome::Inapplicable),
            CandidateState::Unprepared => return Ok(ExperimentOutcome::Deferred),
        };
        if !self.ledger.allows(None) {
            return Ok(ExperimentOutcome::Deferred);
        }
        if !session.is_admitted(executable, &self.points[point].cases[case].values)? {
            self.report.numerical_pending_attempts += 1;
            return Ok(ExperimentOutcome::Deferred);
        }
        let prepared_candidate = executable;
        let executable = session.executable(prepared_candidate)?;
        let started = Instant::now();
        let reference = session.domain().reference();
        let outcome = self.observer.observe(ObservationRequest {
            candidate: prepared_candidate,
            reference: reference.view(),
            executable,
            precision: session.domain().precision(),
            case: &self.points[point].cases[case],
            protocol,
            memory_limit: self.options.experiment_memory_bytes,
            reference_work_limit: self.options.reference_work_limit,
            deadline: self.ledger.deadline(),
        });
        drop(reference);
        let elapsed = started.elapsed();
        self.ledger.costs.observation += elapsed;
        if protocol.trials == ObservationProtocol::SCREEN.trials {
            self.points[point].cost.record(elapsed);
        } else {
            self.points[point].confirmation_cost.record(elapsed);
        }
        let observation = match outcome {
            Ok(observation) => observation,
            Err(
                ObservationError::Capacity { .. }
                | ObservationError::ReferenceLimit { .. }
                | ObservationError::DeadlineExpired,
            ) => {
                self.report.deferred_cases += 1;
                return Ok(ExperimentOutcome::Deferred);
            }
            Err(error) => {
                return Err(PreparationError::Feedback(FeedbackError::Observation(
                    error,
                )));
            }
        };
        if observation.samples.len() != protocol.trials {
            return Err(PreparationError::Feedback(FeedbackError::Observation(
                ObservationError::InvalidCase(
                    "observer returned an incomplete timing block".into(),
                ),
            )));
        }
        self.ledger.costs.input_and_admission += observation.setup_time;
        self.ledger.costs.reference_and_checks += observation.checking_time;
        self.accept_environment(observation.environment);
        if observation.support.depends_on_contents() {
            self.report.content_dependent_observations += 1;
        }
        self.evidence.update([
            observation.support.content_control as u8,
            observation.support.content_addressing as u8,
            observation.support.content_checks as u8,
        ]);
        self.evidence.update(observation.environment);
        self.evidence
            .update(self.candidates[candidate].coordinate.family().digest());
        self.evidence
            .update((self.candidates[candidate].coordinate.choices().len() as u64).to_le_bytes());
        for (_, value) in self.candidates[candidate].coordinate.choices() {
            self.evidence.update(value.to_le_bytes());
        }
        self.evidence
            .update((self.points[point].point.0.len() as u64).to_le_bytes());
        for rank in &self.points[point].point.0 {
            self.evidence.update(rank.to_le_bytes());
        }
        self.evidence
            .update(self.points[point].cases[case].seed.to_le_bytes());
        self.evidence.update((protocol.warmup as u64).to_le_bytes());
        self.evidence.update((protocol.trials as u64).to_le_bytes());
        for sample in &observation.samples {
            self.evidence.update(sample.as_nanos().to_le_bytes());
        }
        Ok(ExperimentOutcome::Measured(observation))
    }

    fn accept_environment(&mut self, environment: [u8; 32]) {
        if self
            .environment
            .is_some_and(|previous| previous != environment)
        {
            self.report.environment_changes += 1;
            self.evidence = Sha256::new();
            self.evidence
                .update(b"seismic-feedback-environment-change-v1");
            self.evidence.update(environment);
            for population in &mut self.points {
                population.reset_for_environment();
            }
        }
        self.environment = Some(environment);
    }

    fn screen<T: TargetFamily, C: NativeCompiler<T>>(
        &mut self,
        session: &mut EvaluationSession<'_, T, C>,
        point: usize,
        candidate: usize,
    ) -> Result<(), PreparationError>
    where
        O: ControlledObserver<T, C::Handle>,
    {
        if self.points[point].attempted.contains(&candidate)
            || self.points[point].deferred.contains(&candidate)
        {
            return Ok(());
        }
        let protocol = ObservationProtocol::SCREEN;
        let observation = match self.observe(session, point, candidate, 0, protocol)? {
            ExperimentOutcome::Measured(observation) => Some(observation),
            ExperimentOutcome::Inapplicable => None,
            ExperimentOutcome::Deferred => {
                self.points[point].deferred.insert(candidate);
                return Ok(());
            }
        };
        if let Some(observation) = observation {
            let score = median(
                &observation
                    .samples
                    .iter()
                    .map(Duration::as_secs_f64)
                    .collect::<Vec<_>>(),
            );
            self.points[point].record_screen(candidate, score);
        }
        let coordinate = self.candidates[candidate].coordinate.clone();
        self.navigator
            .prioritize_boundary(&self.points[point].point, |values| {
                session
                    .domain()
                    .contains(&CandidatePoint::new(coordinate.clone(), values.clone()))
                    .ok()
            });
        self.points[point].attempted.insert(candidate);
        Ok(())
    }

    fn propose_discovery<T: TargetFamily, C: NativeCompiler<T>>(
        &mut self,
        session: &mut EvaluationSession<'_, T, C>,
    ) -> Result<Option<(usize, usize)>, PreparationError>
    where
        O: ControlledObserver<T, C::Handle>,
    {
        self.fresh_point = !self.fresh_point;
        if (self.points.is_empty() || self.fresh_point)
            && self.points.len() < self.options.archive_points
            && !self.navigator.exhausted()
            && !self.navigator.resource_limited
        {
            let next = self.navigator.next(&mut self.random);
            if let Some(point) = next {
                let first = self
                    .navigator
                    .case(session.domain(), &point, self.random.next());
                let second = self
                    .navigator
                    .case(session.domain(), &point, self.random.next());
                let cases = [first, second]
                    .into_iter()
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|error| {
                        PreparationError::Feedback(FeedbackError::Observation(
                            ObservationError::InvalidCase(error),
                        ))
                    })?;
                self.points
                    .push(PointPopulation::new(point, cases.try_into().unwrap()));
                return Ok(Some((self.points.len() - 1, 0)));
            }
        }
        if self.points.is_empty() {
            return Ok(None);
        }
        let point = self.point_cursor % self.points.len();
        self.point_cursor += 1;
        let family = self.family_cursor;
        self.family_cursor = self.family_cursor.wrapping_add(1);
        if let Some(coordinate) = fresh_in_family(session.domain(), family, &mut self.random) {
            if let Some(candidate) = self.add_candidate(coordinate) {
                return Ok(Some((point, candidate)));
            }
        }
        Ok(None)
    }

    fn discover<T: TargetFamily, C: NativeCompiler<T>>(
        &mut self,
        session: &mut EvaluationSession<'_, T, C>,
    ) -> Result<(), PreparationError>
    where
        O: ControlledObserver<T, C::Handle>,
    {
        self.discovery_window.refill();
        if self.discovery_window.is_empty() {
            // Bound proposal work as well as the retained experiment window.
            for _ in 0..32 {
                if !self.ledger.allows(None) || self.discovery_window.len() == 8 {
                    break;
                }
                if let Some(intent) = self.propose_discovery(session)? {
                    let (point, candidate) = intent;
                    if !self.points[point].attempted.contains(&candidate)
                        && !self.points[point].deferred.contains(&candidate)
                        && !self
                            .discovery_window
                            .iter()
                            .any(|(_, _, queued)| *queued == intent)
                    {
                        self.discovery_window.push(intent);
                    }
                }
            }
        }
        // Inspection never compiles. Reinspect every visit: earlier experiments
        // may have made a shared unit resident since the intent was proposed.
        let mut ready = Vec::new();
        for (index, age, &(point, candidate)) in self.discovery_window.iter() {
            let requirements = session.inspect(&self.candidates[candidate].coordinate)?;
            let formation = if self.candidates[candidate].is_prepared() {
                Some(Duration::ZERO)
            } else {
                self.formation_costs.estimate(&requirements.missing, false)
            };
            let observation = self.points[point].cost.ordering();
            let cost = formation.zip(observation).map(|(a, b)| a.saturating_add(b));
            ready.push((index, age, point, candidate, cost, requirements.missing));
        }
        let cost_ordering = true;
        if cost_ordering {
            ready.sort_by(|a, b| order_cost(a.4, a.1, b.4, b.1));
        }
        let Some(first) = ready.first() else {
            return Ok(());
        };
        let selected = (first.2, first.3);
        // A batch contains only already eligible intents from this round. Share
        // native setup, not submissions: each invocation keeps its own endpoint.
        let shared = ready
            .iter()
            .skip(1)
            .find(|item| !first.5.is_empty() && item.5.iter().any(|key| first.5.contains(key)))
            .map(|item| (item.2, item.3));
        let mut batch = vec![selected];
        if let Some(shared) = shared.filter(|_| cost_ordering) {
            self.report.shared_setup_batches += 1;
            batch.push(shared);
        }
        for intent in batch {
            if !self.ledger.allows(None) {
                break;
            }
            let index = self
                .discovery_window
                .iter()
                .find(|(_, _, queued)| **queued == intent)
                .map(|(index, _, _)| index)
                .unwrap();
            self.screen(session, intent.0, intent.1)?;
            if self.points[intent.0].deferred.contains(&intent.1) {
                self.discovery_window.defer(index);
            } else {
                self.discovery_window.remove(index);
            }
        }
        Ok(())
    }

    fn enumerated_candidate<T: TargetFamily, C: NativeCompiler<T>>(
        &self,
        session: &EvaluationSession<'_, T, C>,
        point: usize,
    ) -> Result<Option<CandidateCoordinate>, PreparationError> {
        let Some(coordinates) = &self.finite_candidates else {
            return Ok(None);
        };
        let remaining = coordinates
            .iter()
            .filter(|coordinate| {
                self.coordinates.get(*coordinate).is_none_or(|candidate| {
                    !self.points[point].attempted.contains(candidate)
                        && !self.points[point].deferred.contains(candidate)
                })
            })
            .collect::<Vec<_>>();
        let mut missing = Vec::new();
        let mut needs_formation = false;
        for coordinate in &remaining {
            if self
                .coordinates
                .get(*coordinate)
                .is_some_and(|index| self.candidates[*index].is_prepared())
            {
                continue;
            }
            needs_formation = true;
            for key in session.inspect(coordinate)?.missing {
                if !missing.contains(&key) {
                    missing.push(key);
                }
            }
        }
        let formation = if needs_formation {
            self.formation_costs.estimate(&missing, true)
        } else {
            Some(Duration::ZERO)
        };
        let affordable = affordable_sweep(
            self.ledger.remaining(),
            formation,
            remaining
                .iter()
                .map(|_| self.points[point].cost.admission()),
            self.points[point].confirmation_cost.admission(),
        );
        // A bounded deterministic prefix obtains evidence; subsequent enumeration
        // requires observed affordability and is reconsidered after every visit.
        let enumerate = affordable || self.points[point].attempted.len() < 2;
        if enumerate {
            Ok(remaining.first().map(|coordinate| (*coordinate).clone()))
        } else {
            Ok(None)
        }
    }

    fn next_refinement_point(&mut self) -> Option<usize> {
        for point in &mut self.points {
            if !self.ledger.allows(point.next_stage_cost()) {
                point.refinement_deferred = true;
            }
        }
        self.refinement_round
            .retain(|index| !self.points[*index].refinement_deferred);
        if self.refinement_round.is_empty() {
            let oldest = self
                .points
                .iter()
                .filter(|point| !point.refinement_deferred)
                .map(|point| point.refinement_visits)
                .min()?;
            self.refinement_round = self
                .points
                .iter()
                .enumerate()
                .filter(|(_, point)| {
                    !point.refinement_deferred && point.refinement_visits == oldest
                })
                .map(|(index, _)| index)
                .take(8)
                .collect();
        }
        let priority = |index: usize| {
            let point = &self.points[index];
            let (class, cost) = match point.confirmation_stage() {
                ConfirmationStage::Active { stage } => (
                    0,
                    point.confirmation_cost.ordering().map(|cost| {
                        cost.saturating_mul(16u32.checked_shl(stage).unwrap_or(u32::MAX))
                    }),
                ),
                ConfirmationStage::Queued => (
                    1,
                    point
                        .confirmation_cost
                        .ordering()
                        .map(|cost| cost.saturating_mul(16)),
                ),
                ConfirmationStage::Idle => (2, point.cost.ordering()),
            };
            let gain = point.best_pending_gain();
            let gain_per_cost = cost
                .map(|cost| gain / cost.as_secs_f64().max(f64::MIN_POSITIVE))
                .unwrap_or(0.0);
            (class, cost, gain_per_cost)
        };
        let selected = self
            .refinement_round
            .iter()
            .enumerate()
            .filter(|(_, point)| {
                !self.points[**point].refinement_deferred
                    && self.ledger.allows(self.points[**point].next_stage_cost())
            })
            .min_by(|(_, a), (_, b)| {
                let (ac, at, ag) = priority(**a);
                let (bc, bt, bg) = priority(**b);
                ac.cmp(&bc)
                    // Unknown costs receive one bounded attempt in this round.
                    .then(at.is_some().cmp(&bt.is_some()))
                    .then_with(|| bg.total_cmp(&ag))
                    .then(at.cmp(&bt))
            })
            .map(|(ordinal, _)| ordinal)?;
        let point = self.refinement_round.remove(selected);
        self.points[point].refinement_visits =
            self.points[point].refinement_visits.saturating_add(1);
        Some(point)
    }

    fn refine<T: TargetFamily, C: NativeCompiler<T>>(
        &mut self,
        session: &mut EvaluationSession<'_, T, C>,
    ) -> Result<(), PreparationError>
    where
        O: ControlledObserver<T, C::Handle>,
    {
        let Some(point) = self.next_refinement_point() else {
            return Ok(());
        };
        if !self.points[point].screens.contains_key(&0) {
            return self.screen(session, point, 0);
        }
        if self.points[point].has_confirmation_work() {
            if !self.points[point].refinement_deferred {
                return self.confirm(session, point);
            }
            return Ok(());
        }
        if let Some(coordinate) = self.enumerated_candidate(session, point)? {
            if let Some(candidate) = self.add_candidate(coordinate) {
                self.report.enumerated_screens += 1;
                return self.screen(session, point, candidate);
            }
        }
        // Resident transfer is one sparse edge, never a point-by-candidate product.
        let resident = self
            .candidates
            .iter()
            .enumerate()
            .find(|(index, candidate)| {
                candidate.is_prepared()
                    && !self.points[point].attempted.contains(index)
                    && !self.points[point].deferred.contains(index)
            })
            .map(|(index, _)| index);
        if let Some(candidate) = resident {
            return self.screen(session, point, candidate);
        }
        let parent = self.points[point]
            .screens
            .iter()
            .min_by(|(a, x), (b, y)| x.total_cmp(y).then(a.cmp(b)))
            .map(|(index, _)| *index)
            .unwrap_or(0);
        let mut donors = self.points[point]
            .screens
            .keys()
            .copied()
            .filter(|index| {
                *index != parent
                    && self.candidates[*index].coordinate.family()
                        == self.candidates[parent].coordinate.family()
            })
            .collect::<Vec<_>>();
        donors.sort_unstable();
        let donor = (!donors.is_empty()).then(|| donors[self.random.index(donors.len())]);
        let mutation = if (self.next_operator / 4) % 2 == 0 {
            Operator::Mutate
        } else {
            Operator::Compound
        };
        let operator = [
            mutation,
            Operator::Crossover,
            Operator::Mutate,
            Operator::Fresh,
        ][self.next_operator % 4];
        self.next_operator += 1;
        let operator = if matches!(operator, Operator::Crossover) && donor.is_none() {
            Operator::Mutate
        } else {
            operator
        };
        if let Some(coordinate) = propose(
            session.domain(),
            Some(&self.candidates[parent].coordinate),
            donor.map(|i| &self.candidates[i].coordinate),
            operator,
            &mut self.random,
        ) {
            if let Some(candidate) = self.add_candidate(coordinate) {
                self.screen(session, point, candidate)?;
            }
        }
        Ok(())
    }

    fn event(&mut self, point: usize, case: usize) -> Comparison {
        self.next_event += 1;
        Comparison::new(
            self.next_event,
            self.points[point].cases[case].seed,
            self.environment
                .expect("confirmation requires a measured environment"),
        )
    }

    fn confirm<T: TargetFamily, C: NativeCompiler<T>>(
        &mut self,
        session: &mut EvaluationSession<'_, T, C>,
        point: usize,
    ) -> Result<(), PreparationError>
    where
        O: ControlledObserver<T, C::Handle>,
    {
        let Some(next) = self.points[point].next_promotion() else {
            return Ok(());
        };
        let mut promotion = match next {
            NextPromotion::Resume(promotion) => promotion,
            NextPromotion::Start {
                incumbent,
                challenger,
            } => Promotion {
                incumbent,
                challenger,
                case: 0,
                comparison: self.event(point, 0),
            },
        };
        debug_assert_eq!(
            promotion.comparison.seed(),
            self.points[point].cases[promotion.case].seed
        );
        if promotion.comparison.stage_complete() {
            promotion.comparison.advance();
        }
        while self
            .ledger
            .allows(self.points[point].confirmation_cost.admission())
        {
            let Some(arm) = promotion.comparison.next(&mut self.random) else {
                break;
            };
            let candidate = match arm {
                Arm::Incumbent => promotion.incumbent,
                Arm::Challenger => promotion.challenger,
            };
            let environment = self.environment;
            let observation = match self.observe(
                session,
                point,
                candidate,
                promotion.case,
                ObservationProtocol {
                    warmup: 1,
                    trials: 1,
                },
            )? {
                ExperimentOutcome::Measured(observation) => observation,
                ExperimentOutcome::Inapplicable => return Ok(()),
                ExperimentOutcome::Deferred => {
                    self.points[point].defer_promotion(promotion);
                    return Ok(());
                }
            };
            if environment != self.environment {
                return Ok(());
            }
            promotion
                .comparison
                .record(observation.samples[0], observation.environment);
        }
        match promotion.comparison.verdict() {
            Verdict::Improved if promotion.case == 0 => {
                promotion.case = 1;
                promotion.comparison = self.event(point, 1);
                self.points[point].park_promotion(promotion);
            }
            Verdict::Improved => {
                self.points[point].promote(promotion.challenger);
                for other in &self.points {
                    if other.incumbent != promotion.challenger {
                        self.navigator
                            .prioritize_between(&self.points[point].point, &other.point);
                    }
                }
            }
            Verdict::Pending => {
                self.points[point].park_promotion(promotion);
            }
            Verdict::Inconclusive => self.report.inconclusive_comparisons += 1,
            Verdict::Inferior | Verdict::EnvironmentChanged => {}
        }
        Ok(())
    }

    fn publish<T: TargetFamily, C: NativeCompiler<T>>(
        &mut self,
        session: &mut EvaluationSession<'_, T, C>,
    ) -> Result<(SelectionPolicy, EvaluationIdentity, PlanningReport), PreparationError> {
        let started = Instant::now();
        let mut retained = vec![0];
        let mut cases = Vec::new();
        for population in &self.points {
            if population.incumbent == 0 {
                continue;
            }
            let Some(predicate) = self
                .navigator
                .predicate(&mut session.domain_mut().arena_mut(), &population.point)
            else {
                continue;
            };
            let ordinal = retained
                .iter()
                .position(|candidate| *candidate == population.incumbent)
                .unwrap_or_else(|| {
                    retained.push(population.incumbent);
                    retained.len() - 1
                });
            cases.push((
                session.domain().arena().compile_bool(predicate),
                CandidateIndex::from_usize(ordinal),
            ));
        }
        let policy = loop {
            let requests = retained
                .iter()
                .map(|index| {
                    (
                        self.candidates[*index]
                            .executable()
                            .expect("only prepared winners are retained"),
                        (),
                    )
                })
                .collect();
            match session.policy(NonEmpty::new(requests).unwrap(), |_, candidates| {
                SelectionFunction::ordered_decision(candidates, cases.clone())
            }) {
                Ok(policy) => break policy,
                Err(PreparationError::Planning(_)) if retained.len() > 1 => {
                    retained.pop();
                    cases.retain(|(_, index)| index.as_usize() < retained.len());
                }
                Err(error) => return Err(error),
            }
        };
        let mut evidence = self.evidence.clone();
        evidence.update(session.domain().module().digest());
        evidence.update(session.domain().entry().digest());
        evidence.update(super::EvaluationMethod::Feedback(self.options.clone()).fingerprint());
        evidence.update((self.points.len() as u64).to_le_bytes());
        for population in &self.points {
            if retained.contains(&population.incumbent) {
                evidence.update((population.point.0.len() as u64).to_le_bytes());
                for value in &population.point.0 {
                    evidence.update(value.to_le_bytes());
                }
                let coordinate = &self.candidates[population.incumbent].coordinate;
                evidence.update(coordinate.family().digest());
                evidence.update((coordinate.choices().len() as u64).to_le_bytes());
                for (_, choice) in coordinate.choices() {
                    evidence.update(choice.to_le_bytes());
                }
            }
        }
        let protocol = Sha256::digest(b"seismic-feedback-v2-applicable-only-resident-submission-completion-two-seeds-median-delta-0.05-epsilon-0").into();
        let identity = EvaluationIdentity::new(
            session.domain().device_identity().clone(),
            EvaluationProvenance::new(protocol, evidence.finalize().into()),
        );
        self.report.evaluation_fingerprint = identity.evidence_fingerprint();
        self.report.measurement_environment = self.environment;
        let report = PlanningReport {
            optimization: OptimizationCompletion::Limited(PlanningLimit::FeedbackSearch),
            budget: PlanningBudgetReport::default(),
        };
        self.ledger.published(started.elapsed());
        let (native_code_bytes, native_metadata_bytes, native_budget_exhausted) =
            session.native_usage();
        let (retained_native_code_bytes, retained_native_metadata_bytes) =
            session.retained_native_sizes(&policy)?;
        self.report = FeedbackReport {
            native_code_bytes,
            native_metadata_bytes,
            retained_native_code_bytes,
            retained_native_metadata_bytes,
            native_budget_exhausted,
            elapsed: self.ledger.elapsed(),
            costs: self.ledger.costs.clone(),
            attempted_points: self.points.len(),
            measured_points: self
                .points
                .iter()
                .filter(|point| !point.screens.is_empty())
                .count(),
            prepared_candidates: self
                .candidates
                .iter()
                .filter(|candidate| candidate.is_prepared())
                .count(),
            confirmation_events: self.next_event,
            construction_pending_paths: self.construction.pending_paths(),
            initialization_pending_paths: self.construction.initialization_pending_paths(),
            confirmed_points: cases.len(),
            unresolved_witness_searches: self.navigator.unresolved,
            ..self.report.clone()
        };
        Ok((policy, identity, report))
    }
}

impl<T: TargetFamily, C: NativeCompiler<T>, O: ControlledObserver<T, C::Handle>>
    CandidateEvaluator<T, C> for FeedbackEvaluator<O>
{
    fn evaluate(
        &mut self,
        session: &mut EvaluationSession<'_, T, C>,
    ) -> Result<(SelectionPolicy, EvaluationIdentity, PlanningReport), PreparationError> {
        let environment = self
            .observer
            .environment()
            .map_err(|error| PreparationError::Feedback(FeedbackError::Observation(error)))?;
        self.accept_environment(environment);
        if self.candidates.is_empty() {
            let coordinate = session
                .domain()
                .canonicalize(session.domain().universal_proposal())
                .expect("universal coordinate is canonical");
            self.add_candidate(coordinate);
            if !self.prepare(session, 0)?.is_prepared() {
                return Err(PreparationError::UniversalClosure(
                    "feedback could not establish its general implementation".into(),
                ));
            }
            // Establish an immediately publishable incumbent and measure its reserve.
            self.publish(session)?;
        }
        while self.ledger.allows(None) {
            let discovery = !self.discovery_window.is_empty()
                || (!self.navigator.exhausted()
                    && !self.navigator.resource_limited
                    && self.points.len() < self.options.archive_points)
                || self.candidates.len() < self.options.archive_candidates
                || (self.construction.has_work()
                    && self.construction_allowance.work_units > 0
                    && self.construction_allowance.wall_time > Duration::ZERO);
            let refinement = self.points.iter().any(|point| {
                !point.refinement_deferred && self.ledger.allows(point.next_stage_cost())
            });
            let Some(lane) = self.ledger.next_lane(discovery, refinement) else {
                break;
            };
            let started = Instant::now();
            match lane {
                Lane::Discovery => {
                    if self.construction.has_work() && self.construction_allowance.work_units > 0 {
                        let mut slice = crate::candidate_domain::ConstructionAllowance {
                            work_units: self.construction_allowance.work_units.min(64),
                            wall_time: self
                                .construction_allowance
                                .wall_time
                                .min(Duration::from_millis(2)),
                        };
                        let before = slice;
                        self.construction.advance(session.domain_mut(), &mut slice);
                        let used = before.work_units - slice.work_units;
                        self.construction_allowance.work_units -= used;
                        self.report.construction_work_units += used;
                        self.construction_allowance.wall_time = self
                            .construction_allowance
                            .wall_time
                            .saturating_sub(before.wall_time - slice.wall_time);
                        self.finite_candidates = self
                            .construction
                            .complete()
                            .then(|| {
                                finite_coordinates(
                                    session.domain(),
                                    self.options.archive_candidates.min(4096),
                                )
                            })
                            .flatten();
                    }
                    self.discover(session)?;
                }
                Lane::Refinement => self.refine(session)?,
            }
            self.ledger.charge(lane, started.elapsed());
        }
        let policy = self.publish(session)?;
        Ok(policy)
    }
}
