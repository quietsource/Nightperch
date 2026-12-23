//! A prompt's merged-expert passes: the pass sizes a load's arena holds
//! one of ([`pass_ladder`], `ByPass`); the routed seconds a prompt takes in
//! passes of a size are the cost model's
//! (`perchcore_cost_model::routed_prompt_seconds`).

use crate::planning::PassLaunches;
use std::num::NonZeroUsize;

/// The pass sizes up to `most`: one launch, then doubling, to `most`,
/// which it always ends at.
pub(crate) fn pass_ladder(most: PassLaunches) -> Vec<PassLaunches> {
    let mut ladder = vec![PassLaunches::FLOOR];
    let mut launches = 1usize;
    while launches < most.get() {
        launches = launches.saturating_mul(2).min(most.get());
        ladder.push(PassLaunches::new(NonZeroUsize::new(launches).expect("a ladder rung is at least one launch")));
    }
    ladder
}
