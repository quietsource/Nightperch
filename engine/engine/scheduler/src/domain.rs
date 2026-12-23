//! Logical operation grouping for one native physical executor domain.
//!
//! The physical domain owns programs, resident state, in-flight advances and
//! reconciliation. This module only keeps compatible operations together and
//! identifies the lane the service must submit next.

use perchcore_executor::{
    Completion, CompletionWake, DomainError, DomainRequirements, HeadFlight, NativeFamily, Operation,
    PendingOperationOutcome, PrimingCompletionFlight, TargetContinuation, ProgramFamily, ReservedResources, StateBindings, SubmitFailure,
    TargetFlight, VisionFlight,
};
pub use perchcore_executor::{ExecutorDomain, ResumeState};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DomainLane {
    Target,
    Head,
    Encoder,
}

impl DomainLane {
    fn for_operation(operation: &Operation) -> Self {
        match operation {
            Operation::Forward { .. } => Self::Target,
            Operation::Head { .. } => Self::Head,
            Operation::Encode { .. } => Self::Encoder,
        }
    }
}

pub struct OperationGroup {
    lane: DomainLane,
    operations: Vec<Operation>,
}

impl OperationGroup {
    pub fn lane(&self) -> DomainLane {
        self.lane
    }
    pub fn operations(&self) -> &[Operation] {
        &self.operations
    }
    pub fn into_operations(self) -> Vec<Operation> {
        self.operations
    }

    /// Keep a capacity-limited launch's last request for a later physical
    /// launch without changing its logical round or operation order.
    pub fn split_last(mut self) -> Result<(Self, Self), Self> {
        if self.operations.len() < 2 {
            return Err(self);
        }
        let last = self
            .operations
            .pop()
            .expect("group has at least two operations");
        let tail = Self {
            lane: self.lane,
            operations: vec![last],
        };
        Ok((self, tail))
    }
}

/// Preserve input order while coalescing adjacent operations that may share
/// a launch (`ExecutorDomain::shares_launch`, which every reservation holds
/// the group to); another operation starts a new group, so dependencies
/// never leap across an intervening lane.
pub fn group<F: ProgramFamily>(
    domain: &ExecutorDomain<F>,
    operations: Vec<Operation>,
) -> Vec<OperationGroup> {
    let mut groups: Vec<OperationGroup> = Vec::new();
    for operation in operations {
        match groups.last_mut().filter(|group| domain.shares_launch(&group.operations, &operation)) {
            Some(existing) => existing.operations.push(operation),
            None => groups.push(OperationGroup {
                lane: DomainLane::for_operation(&operation),
                operations: vec![operation],
            }),
        }
    }
    groups
}

pub enum DomainFlight<F: ProgramFamily = NativeFamily> {
    Target(TargetFlight<F>),
    Head(HeadFlight<F>),
    Vision(VisionFlight<F>),
    Priming(PrimingCompletionFlight<F>),
}

impl<F: ProgramFamily> DomainFlight<F> {
    pub fn completion(&mut self) -> &mut dyn Completion {
        match self {
            Self::Target(flight) => flight.completion(),
            Self::Head(flight) => flight.completion(),
            Self::Vision(flight) => flight.completion(),
            Self::Priming(flight) => flight.completion(),
        }
    }
}

/// A finished flight's outcomes, still owning their physical transactions.
pub enum FlightOutcomes {
    Target(Vec<PendingOperationOutcome>),
    Head(Vec<PendingOperationOutcome>),
    Vision(PendingOperationOutcome),
    Priming(perchcore_executor::RequestId),
}

/// Reserve and submit one group. Submission moves the bindings into the
/// flight and registers `wake` with its completion; a refusal returns them.
pub fn submit_group<F: ProgramFamily>(
    domain: &mut ExecutorDomain<F>,
    bindings: StateBindings,
    group: &OperationGroup,
    max_group_places: Option<usize>,
    wake: CompletionWake,
) -> Result<DomainFlight<F>, SubmitFailure> {
    let mut flight = submit(domain, bindings, group, max_group_places)?;
    flight.completion().notify(wake);
    Ok(flight)
}

fn submit<F: ProgramFamily>(
    domain: &mut ExecutorDomain<F>,
    mut bindings: StateBindings,
    group: &OperationGroup,
    max_group_places: Option<usize>,
) -> Result<DomainFlight<F>, SubmitFailure> {
    let operations = group.operations.as_slice();
    let reserve_started = (group.lane == DomainLane::Head
        && std::env::var_os("PERCHCORE_TRACE_FLIGHTS").is_some())
    .then(std::time::Instant::now);
    let resources = match domain.reserve_capped(&mut bindings, operations, max_group_places) {
        Ok(reservation) => reservation.into_resources(),
        Err(error) => return Err(SubmitFailure::Refused(error, bindings)),
    };
    if let Some(started) = reserve_started {
        eprintln!(
            "flight head reserve_ms={:.3}",
            started.elapsed().as_secs_f64() * 1000.0
        );
    }
    let submitted = match (group.lane, resources) {
        (DomainLane::Target, ReservedResources::Target(reservation)) => domain
            .submit_target(bindings, operations, reservation)
            .map(DomainFlight::Target),
        (DomainLane::Head, ReservedResources::Head(graph_workspace, graph_output, advances)) => {
            domain
                .submit_head(bindings, operations, graph_workspace, graph_output, advances)
                .map(DomainFlight::Head)
        }
        (DomainLane::Encoder, ReservedResources::Vision(workspace, output)) => {
            let [operation @ Operation::Encode { .. }] = operations else {
                return Err(SubmitFailure::Refused(
                    DomainError::Input("vision group must contain one encode operation".into()),
                    bindings,
                ));
            };
            domain
                .submit_vision(bindings, operation, workspace, output)
                .map(DomainFlight::Vision)
        }
        _ => {
            return Err(SubmitFailure::Refused(
                DomainError::Invariant(perchcore_executor::InvariantError {
                    context: "reserved domain submission",
                    detail: "reserved resource lane differs from operation group".into(),
                }),
                bindings,
            ));
        }
    };
    submitted.map_err(|failure| match failure {
        SubmitFailure::Refused(DomainError::Capacity(capacity), bindings)
            if !matches!(
                capacity.resource,
                perchcore_executor::ResourceKind::DeviceMemory
                    | perchcore_executor::ResourceKind::HostStaging
            ) =>
        {
            SubmitFailure::Refused(
                DomainError::Invariant(perchcore_executor::InvariantError {
                    context: "reserved domain submission",
                    detail: format!("reserved capacity became unavailable: {capacity}"),
                }),
                bindings,
            )
        }
        other => other,
    })
}

/// Finish a completed flight: its outcomes, and the bindings it held. A
/// target flight that is the prompt chunk `closing` its request's prompt
/// publishes its result before its drafter entry finishes.
pub fn finish<F: ProgramFamily>(
    domain: &mut ExecutorDomain<F>,
    flight: DomainFlight<F>,
    closing: bool,
) -> Result<(FlightOutcomes, TargetContinuation<F>), DomainError> {
    match flight {
        DomainFlight::Target(flight) => {
            domain.finish_target_for_publication(flight, closing)
                .map(|(outcomes, continuation)| (FlightOutcomes::Target(outcomes), continuation))
        }
        DomainFlight::Head(flight) => domain
            .finish_head(flight)
            .map(|(outcomes, bindings)| (FlightOutcomes::Head(outcomes), TargetContinuation::Ready(bindings))),
        DomainFlight::Vision(flight) => domain
            .finish_vision(flight)
            .map(|(outcome, bindings)| (FlightOutcomes::Vision(outcome), TargetContinuation::Ready(bindings))),
        DomainFlight::Priming(flight) => domain
            .finish_priming(flight)
            .map(|(request, bindings)| (FlightOutcomes::Priming(request), TargetContinuation::Ready(bindings))),
    }
}

pub fn requirements<F: ProgramFamily>(
    domain: &ExecutorDomain<F>,
    group: &OperationGroup,
) -> Result<DomainRequirements, DomainError> {
    domain.requirements(&group.operations)
}
