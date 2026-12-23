//! Evaluator-owned traversal of source construction choices. The domain owns
//! the suspended builders; this cursor chooses which path receives work next.

use crate::candidate_domain::{
    CandidateDomain, ConstructionAllowance, ConstructionCoordinate, ConstructionPending,
    Materialization,
};
use seismic_native_target::TargetFamily;
use std::collections::VecDeque;
use std::time::Duration;

pub(crate) struct ConstructionTraversal {
    frontier: VecDeque<ConstructionCoordinate>,
    unresolved: Vec<ConstructionCoordinate>,
}

impl ConstructionTraversal {
    pub(crate) fn new<B: TargetFamily>(domain: &CandidateDomain<'_, B>) -> Self {
        let general = domain.general_construction();
        Self {
            frontier: domain
                .root_selections()
                .into_iter()
                .map(ConstructionCoordinate::root)
                .filter(|coordinate| coordinate != &general)
                .collect(),
            unresolved: Vec::new(),
        }
    }
    pub(crate) fn complete(&self) -> bool {
        self.frontier.is_empty() && self.unresolved.is_empty()
    }
    pub(crate) fn pending_paths(&self) -> usize {
        self.frontier.len()
    }
    pub(crate) fn initialization_pending_paths(&self) -> usize {
        self.unresolved.len()
    }
    pub(crate) fn has_work(&self) -> bool {
        !self.frontier.is_empty()
    }

    pub(crate) fn advance<B: TargetFamily>(
        &mut self,
        domain: &mut CandidateDomain<'_, B>,
        allowance: &mut ConstructionAllowance,
    ) {
        while allowance.work_units > 0 && allowance.wall_time > Duration::ZERO {
            let Some(coordinate) = self.frontier.pop_front() else {
                break;
            };
            let result = domain.advance(&coordinate, *allowance);
            allowance.work_units = allowance.work_units.saturating_sub(result.work_units);
            allowance.wall_time = allowance.wall_time.saturating_sub(result.elapsed);
            match result.state {
                Materialization::Choice(choice) => {
                    // Queue every alternative fairly. Whichever successor is
                    // visited first consumes the retained parent; later siblings
                    // reconstruct their prefix under charged allowance.
                    for selected in &choice.alternatives {
                        self.frontier
                            .push_back(coordinate.select(&choice, selected.clone()));
                    }
                }
                Materialization::Pending(ConstructionPending::WorkAllowance) => {
                    self.frontier.push_back(coordinate);
                    break;
                }
                Materialization::Pending(
                    ConstructionPending::Initialization(_)
                    | ConstructionPending::Capacity(_)
                    | ConstructionPending::RepresentationView { .. },
                ) => {
                    self.unresolved.push(coordinate);
                }
                Materialization::Ready(_) | Materialization::Excluded(_) => {}
            }
        }
    }
}
