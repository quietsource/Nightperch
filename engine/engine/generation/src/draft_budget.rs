//! The proposal budget shared by sequential and block drafters.

use perchcore_executor::draft_ladder;

/// A round's proposal budget, excluding its anchor and target bonus token:
/// the proposals the drafter generates and the prefix of them offered to
/// verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DraftBudget {
    pub generated: usize,
    pub verified: usize,
}

/// How a load's rounds take their proposal budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum DraftPolicy {
    /// Every round takes this budget.
    Fixed(DraftBudget),
    /// Each round's budget is chosen from what the load's rounds measure,
    /// among the widths the load prepared up to its proposal width.
    Adaptive,
}

impl DraftBudget {
    pub fn new(generated: usize, verified: usize) -> Result<Self, String> {
        if verified > generated || generated > u8::MAX as usize {
            return Err("draft budget requires verified <= generated <= 255".into());
        }
        Ok(Self {
            generated,
            verified,
        })
    }

    /// The proposals a round generates when it may produce at most `limit`:
    /// the widest width of the budget's ladder ([`draft_ladder`], what a
    /// load of this budget prepares) that fits, none when none does. Away
    /// from a request's end that is the budget's own generated count.
    pub fn generated_within(&self, limit: usize) -> usize {
        draft_ladder(self.generated)
            .into_iter()
            .rev()
            .find(|width| *width <= limit)
            .unwrap_or(0)
    }

    /// Whether a method drafting at most `cap` proposals can serve this
    /// budget. A budget that generates proposals must offer at least one.
    pub fn validate(&self, cap: usize) -> Result<(), String> {
        if self.verified <= self.generated
            && self.generated <= cap.min(u8::MAX as usize)
            && (self.generated == 0 || self.verified > 0)
        {
            Ok(())
        } else {
            Err("draft budget is invalid or exceeds the method's proposal width".into())
        }
    }
}
