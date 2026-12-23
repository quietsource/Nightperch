//! A prompt group's scratch: the records a prompt converts each streamed
//! layer's cold experts through, in sub-passes of as many experts as it
//! holds. The bank's floor already holds a decode step's set; what a group
//! holds beyond it is an optional committed claim on the lender's store,
//! taken as the group opens from what yields at once (free room, spare
//! granules, bank slots above the floor), never preempting a sequence and
//! never refused, and held, fixed, until the group closes.

use super::ledger::{Claim, Claiming, CommittedKind, Ledger};
use std::num::NonZeroU64;

/// What a group's scratch is sized from: the bank's header-derived counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScratchShape {
    /// The decode step's set, which the floor holds.
    pub decode: u64,
    /// The widest streamed layer's cold need: the records a prompt converts
    /// a layer through in one pass.
    pub cold: u64,
    /// One record of the lender's, in its store.
    pub record_bytes: NonZeroU64,
}

/// A prompt group's scratch, held from its open to its close: `S`, the
/// records its sub-passes convert through, and the committed claim for
/// those beyond the decode set.
#[must_use]
pub struct PromptScratch {
    claim: Claim,
    records: u64,
}

impl PromptScratch {
    /// The scratch of a group opening now in `ledger` (the lender's store),
    /// claimed in `claiming`:
    /// `S = min(cold, decode + the most records that yield at once)`, at
    /// least the decode set, which the floor holds; fixed for the group.
    pub fn open(ledger: &Ledger, claiming: &Claiming, shape: ScratchShape) -> Self {
        let wanted = shape.cold.saturating_sub(shape.decode);
        let (claim, more) = ledger.claim_units(claiming, CommittedKind::Scratch, shape.record_bytes, wanted);
        Self { claim, records: shape.cold.min(shape.decode + more) }
    }

    /// `S`: the records the group's sub-passes convert each layer through.
    pub fn records(&self) -> u64 {
        self.records
    }

    /// The bytes it commits beyond the floor's decode set.
    pub fn bytes(&self) -> u64 {
        self.claim.bytes()
    }
}
