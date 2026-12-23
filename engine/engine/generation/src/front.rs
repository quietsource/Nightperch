//! The MTP head of its own history on a load that fronts
//! (`perchcore_executor::TwoRowDecode`): its generations never propose on
//! their own. Every decode round is a pass in the form its launch grants
//! (§7.1), on the chain of guesses the head made past the pending token:
//!
//! - A **front pass** (`FrontGrant::UpTo`, `FrontGrant::Exactly`) runs the
//!   chain as front rows and enters the head on the device right behind it
//!   (`ChainEntry`): the head commits one entry row, the pass's exact
//!   selection paired with the exact row's feature, and its selections make
//!   the next pass's chain. No feature crosses to the host.
//! - A **verify pass** (`FrontGrant::Verify`) runs the chain as acceptable
//!   rows and enters nothing behind it: its accepted rows' pairs, their
//!   features read to the host, wait for the next round, which first enters
//!   them in one host head transaction that drafts the next chain from the
//!   last of them (the drafting MTP's [`HeadTransaction`]).
//!
//! So the head's history either ends level with the target, past it by the
//! pending token ([`DraftTail::Entered`]), where a round runs either form;
//! or trails it ([`DraftTail::Trailing`]), where a round is that head
//! transaction, whatever its grant, and leaves the head level again. The
//! prompt's closing chunk enters the head on the device behind its drafter
//! entry, with its selection and boundary feature, as a front pass does;
//! history the device did not enter (a replay, or a chunk entered on the
//! host because the head trailed it) trails, as a verify pass's does.

use crate::{
    method::{DevicePriming, DraftTail, OpenFeature, PendingRows},
    mtp::{DrafterState, HeadTransaction},
    DraftCheckpoint, FrontEntry, MethodCheckpoint, MethodCheckpointError, MethodEffects, MethodState, Propose,
    Verification,
};
use perchcore_executor::{
    ChainEntry, DraftForm, FeatureReader, FeatureRef, FrontGrant, HeadPhase, Operation, Outcome, RequestId,
    SelectSpec, TokenId,
};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

/// Unentered verify pairs whose conditioning features remain on the device
/// (`FeatureRef`, zero D2H copy) until the immediately following `Operation::Head`
/// consumes them on-device. Never retained inside a checkpoint.
#[derive(Clone)]
struct DevicePending {
    tokens: Vec<TokenId>,
    features: FeatureRef,
}

/// A head decoding in front and verify passes, of its own history.
#[derive(Clone)]
pub(crate) struct FrontState {
    /// Head rows entered: the next entry row's position.
    position: usize,
    /// Target rows whose pairs the head never entered (depth-0 plain passes
    /// that skipped chaining into the head). Its history continues contiguously
    /// at `position` from the next pair it is given.
    skipped: usize,
    /// Where its history ends: level with the target's rows once it entered
    /// their successor, on the device behind a selecting step or on the
    /// host by a head transaction; trailing them by the pairs a verify
    /// pass accepted, or history the device did not enter; or empty after
    /// skipped depth-0 plain passes.
    tail: DraftTail,
    /// On-device pending pairs from a verify pass (`PassForm::Verify`), kept
    /// off the host until consumed by the next round's `Operation::Head`.
    pending_device: Option<DevicePending>,
    /// The in-flight round work, if any: a target pass started from the
    /// level/skipped head, or a host head transaction entering pairs.
    round: FrontRound,
    /// Proposal count bound of this fronting MTP head (sizes drafting entry
    /// row classes to `proposals + 1`).
    proposals: usize,
    /// Maximum rows any single `Operation::Head` emitted by this state may
    /// carry (bound by the executor domain's `max_launch_rows`).
    max_entry_rows: Option<usize>,
    /// Shared runtime-yield flag owned by `Mtp` and driven by `ExecutorDomain`.
    yielded: Arc<AtomicBool>,
    /// Per-request pass counters for `tracing::info!` telemetry.
    summary: crate::DraftSummary,
}

/// The form of a pass ([`FrontState::front`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PassForm {
    /// Depth-0 plain pass: enters nothing into the head, publishes no features.
    Plain,
    /// Front rows (`depth >= 1`), the head entering its selection behind it on
    /// the device.
    Front,
    /// Acceptable rows, entering nothing behind it.
    Verify,
}

/// In-flight round state of a fronting head: a target pass and a host head
/// transaction are mutually exclusive.
#[derive(Clone)]
enum FrontRound {
    /// No pass or host head transaction is in flight.
    Idle,
    /// A target pass started on `anchor`, until it is observed
    /// (or superseded / checkpointed after abandonment).
    Pass { form: PassForm, anchor: TokenId },
    /// A host head transaction entering pairs, until it reconciles.
    Head(HeadTransaction),
}

impl FrontState {

    pub(crate) fn restore_with_yield(
        proposals: usize,
        max_entry_rows: Option<usize>,
        checkpoint: Option<&MethodCheckpoint>,
        yielded: Arc<AtomicBool>,
    ) -> Result<Self, String> {
        let state = match checkpoint {
            None => {
                return Ok(Self {
                    position: 0,
                    skipped: 0,
                    tail: DraftTail::EMPTY,
                    pending_device: None,
                    round: FrontRound::Idle,
                    proposals,
                    max_entry_rows,
                    yielded,
                    summary: crate::DraftSummary::default(),
                });
            }
            Some(MethodCheckpoint::Mtp(state)) => state,
            Some(_) => return Err("another method's checkpoint cannot restore MTP state".into()),
        };
        Ok(Self {
            position: state.position,
            skipped: state.skipped,
            tail: state.tail.clone(),
            pending_device: None,
            round: FrontRound::Idle,
            proposals,
            max_entry_rows,
            yielded,
            summary: crate::DraftSummary::default(),
        })
    }

    fn draft_entry_cap(&self, proposals: usize) -> usize {
        let base = self.proposals + 1;
        match self.max_entry_rows {
            Some(cap) => base.min(cap.saturating_sub(proposals.saturating_sub(1)).max(1)),
            None => base,
        }
    }

    fn is_yielded(&self) -> bool {
        self.yielded.load(Ordering::Relaxed)
    }

    /// Enter `pairs` as a head transaction at the head's position, drafting
    /// a proposal per `proposals`.
    fn enter(
        &mut self,
        request: RequestId,
        pairs: PendingRows,
        phase: HeadPhase,
        proposals: &[SelectSpec],
    ) -> Result<MethodEffects, String> {
        let transaction =
            HeadTransaction::new(request, phase, pairs, self.position, proposals.to_vec(), DraftForm::Chained)?;
        let operation = transaction.operation().clone();
        self.round = FrontRound::Head(transaction);
        Ok(MethodEffects {
            operations: vec![operation],
        })
    }

    /// Enter `tokens` conditioned by leading `0..tokens.len()` rows of on-device
    /// `features` at the head's position, drafting a proposal per `proposals`.
    fn enter_device(
        &mut self,
        request: RequestId,
        tokens: Vec<TokenId>,
        features: FeatureRef,
        phase: HeadPhase,
        proposals: &[SelectSpec],
    ) -> Result<MethodEffects, String> {
        let transaction = HeadTransaction::new_device(
            request,
            phase,
            tokens,
            features,
            self.position,
            proposals.to_vec(),
            DraftForm::Chained,
        )?;
        let operation = transaction.operation().clone();
        self.round = FrontRound::Head(transaction);
        Ok(MethodEffects {
            operations: vec![operation],
        })
    }
}

impl MethodState for FrontState {
    fn fork_transition(&self) -> Box<dyn MethodState> {
        Box::new(self.clone())
    }

    /// The head enters a chunk on the device where it holds every pair
    /// before the chunk's: trailing it by the last row's feature, if any,
    /// the device's, its entry pairs the chunk's first token with that
    /// feature; level with the target, having entered the chunk's first
    /// token (a prefix resumed past a closing chunk's or a pass's entry),
    /// its entry is the chunk's pairs past that token (`Priming`).
    fn suppresses_head_work(&self) -> bool {
        self.is_yielded()
    }

    fn suspend_for_yield(&mut self) {
        let dropped_tx = match std::mem::replace(&mut self.round, FrontRound::Idle) {
            FrontRound::Head(transaction) => transaction.entered_rows(),
            FrontRound::Idle | FrontRound::Pass { .. } => 0,
        };
        let dropped_device = self.pending_device.take().map_or(0, |d| d.tokens.len());
        let has_trailing = self.tail.rows() > 0;
        let dropped_tail = if dropped_tx > 0 || dropped_device > 0 || has_trailing {
            std::mem::replace(&mut self.tail, DraftTail::EMPTY).rows()
        } else {
            0
        };
        self.skipped = self
            .skipped
            .checked_add(dropped_tx)
            .and_then(|s| s.checked_add(dropped_device))
            .and_then(|s| s.checked_add(dropped_tail))
            .expect("MTP skipped count exhausted");
    }

    fn draft_summary(&self) -> Option<(&'static str, crate::DraftSummary)> {
        Some(("MTP-front", self.summary))
    }

    fn device_priming(&self) -> Option<DevicePriming> {
        if self.pending_device.is_some()
            || self.is_yielded()
            || !matches!(self.round, FrontRound::Idle)
        {
            return None;
        }
        match &self.tail {
            DraftTail::Trailing {
                pending: None,
                open: None,
            }
            | DraftTail::Entered(_) => Some(DevicePriming {
                position: self.position,
                skipped: self.skipped,
                pairs_previous: false,
            }),
            DraftTail::Trailing {
                pending: None,
                open: Some(OpenFeature::Device(_)),
            } => Some(DevicePriming {
                position: self.position,
                skipped: self.skipped,
                pairs_previous: true,
            }),
            _ => None,
        }
    }

    fn prepare_prefill(
        &mut self,
        request: RequestId,
        next_token: TokenId,
        draft_from: usize,
    ) -> Result<MethodEffects, String> {
        if self.pending_device.is_some()
            || self.is_yielded()
            || !matches!(self.round, FrontRound::Idle)
        {
            return Ok(MethodEffects::default());
        }
        let draft_from = draft_from.saturating_sub(self.skipped);
        let (to_enter, next_tail) = match &self.tail {
            DraftTail::Trailing {
                pending: None,
                open: None | Some(OpenFeature::Device(_)),
            }
            | DraftTail::Entered(_) => return Ok(MethodEffects::default()),
            DraftTail::Trailing {
                pending: Some(_),
                open: None | Some(OpenFeature::Device(_)),
            } => {
                let DraftTail::Trailing {
                    pending: Some(pairs),
                    open,
                } = std::mem::replace(&mut self.tail, DraftTail::EMPTY)
                else {
                    unreachable!()
                };
                let (head, remainder) = match self.max_entry_rows {
                    Some(cap) if pairs.tokens.len() > cap => pairs.split_prefix(cap)?,
                    _ => (pairs, None),
                };
                (
                    head,
                    DraftTail::Trailing {
                        pending: remainder,
                        open,
                    },
                )
            }
            DraftTail::Trailing {
                pending,
                open: Some(OpenFeature::Host(_)),
            } => {
                let pending_len = pending.as_ref().map_or(0, |rows| rows.tokens.len());
                if self.max_entry_rows.is_some_and(|cap| pending_len >= cap) {
                    let DraftTail::Trailing {
                        pending: Some(pairs),
                        open,
                    } = std::mem::replace(&mut self.tail, DraftTail::EMPTY)
                    else {
                        unreachable!()
                    };
                    let cap = self.max_entry_rows.unwrap();
                    let (head, remainder) = pairs.split_prefix(cap)?;
                    (
                        head,
                        DraftTail::Trailing {
                            pending: remainder,
                            open,
                        },
                    )
                } else {
                    let DraftTail::Trailing {
                        pending,
                        open: Some(OpenFeature::Host(open_rows)),
                    } = std::mem::replace(&mut self.tail, DraftTail::EMPTY)
                    else {
                        unreachable!()
                    };
                    let to_enter = PendingRows::joined(pending, vec![next_token], open_rows)?;
                    (to_enter, DraftTail::Entered(next_token))
                }
            }
        };
        self.tail = next_tail;
        self.enter(request, to_enter, HeadPhase::Priming { draft_from }, &[])
    }

    fn prime(
        &mut self,
        request: RequestId,
        tokens: &[TokenId],
        next: Option<TokenId>,
        features: Option<FeatureRef>,
        draft_from: usize,
        primed: Option<usize>,
        reader: &mut dyn FeatureReader,
    ) -> Result<MethodEffects, String> {
        match self.round {
            FrontRound::Idle => {}
            FrontRound::Pass { .. } => return Err("MTP cannot prime while a pass is in flight".into()),
            FrontRound::Head(_) => return Err("MTP already has an unresolved head transaction".into()),
        }
        if self.is_yielded() {
            let dropped_device = self.pending_device.take().map_or(0, |d| d.tokens.len());
            let dropped_tail = std::mem::replace(&mut self.tail, DraftTail::EMPTY).rows();
            self.skipped = self
                .skipped
                .checked_add(dropped_device)
                .and_then(|s| s.checked_add(dropped_tail))
                .and_then(|s| s.checked_add(tokens.len()))
                .ok_or("MTP head position exhausted")?;
            return Ok(MethodEffects::default());
        }
        let features = features.ok_or("MTP priming requires the chunk's target features")?;
        if let Some(primed) = primed {
            if self.device_priming().map(|p| p.position) != Some(self.position)
                || primed > tokens.len()
            {
                return Err("MTP state cannot take a device-primed chunk".into());
            }
            if matches!(self.tail, DraftTail::Entered(token) if tokens.first() != Some(&token)) {
                return Err("the chunk's first token differs from the successor MTP entered".into());
            }
            self.position = self
                .position
                .checked_add(primed)
                .ok_or("MTP head position exhausted")?;
            self.tail = match next {
                // The chunk closing the prompt selected `next`, and its head
                // launch behind it entered it with the chunk's boundary
                // feature (`ChainEntry`).
                Some(next) => {
                    self.position = self
                        .position
                        .checked_add(1)
                        .ok_or("MTP head position exhausted")?;
                    DraftTail::Entered(next)
                }
                None => DraftTail::Trailing {
                    pending: None,
                    open: Some(OpenFeature::Device(
                        features
                            .boundary()
                            .ok_or("MTP priming requires an independently owned boundary feature")?
                            .downgrade(),
                    )),
                },
            };
            return Ok(MethodEffects::default());
        }
        let Some((&first, rest)) = tokens.split_first() else {
            return Err("MTP cannot prime an empty target chunk".into());
        };
        let rows = DrafterState::read(reader, features, 0, tokens.len())?;
        // Each chunk row's feature selected the token after it; the head
        // pairs the chunk's first token with the feature before the chunk,
        // unless it entered that pair already.
        let tail = std::mem::replace(&mut self.tail, DraftTail::EMPTY);
        let mut pending = match (self.pending_device.take(), tail) {
            (Some(device), _) => {
                let device_rows = DrafterState::read(reader, device.features, 0, device.tokens.len())?;
                Some(PendingRows::joined(None, device.tokens, device_rows)?)
            }
            (None, DraftTail::Entered(token)) if token == first => None,
            (None, DraftTail::Entered(_)) => {
                return Err("the chunk's first token differs from the successor MTP entered".into());
            }
            (None, DraftTail::Trailing { pending, open: Some(open) }) => Some(PendingRows::joined(
                pending,
                vec![first],
                DrafterState::open_rows(reader, open)?,
            )?),
            (None, DraftTail::Trailing { pending, open: None }) => pending,
        };
        if !rest.is_empty() {
            pending = Some(PendingRows::joined(
                pending,
                rest.to_vec(),
                rows.slice(0, rest.len()).map_err(|error| error.to_string())?,
            )?);
        }
        let last = rows
            .slice(tokens.len() - 1, 1)
            .map_err(|error| error.to_string())?;
        let split_pending = |pending: Option<PendingRows>| -> Result<(Option<PendingRows>, Option<PendingRows>), String> {
            match (pending, self.max_entry_rows) {
                (Some(pairs), Some(cap)) if pairs.tokens.len() > cap => {
                    let (head, remainder) = pairs.split_prefix(cap)?;
                    Ok((Some(head), remainder))
                }
                (pairs, _) => Ok((pairs, None)),
            }
        };
        let (to_enter, next_tail) = match next {
            Some(next) => {
                let pending = Some(PendingRows::joined(pending, vec![next], last)?);
                let (to_enter, excess) = split_pending(pending)?;
                let tail = match excess {
                    Some(remainder) => DraftTail::Trailing {
                        pending: Some(remainder),
                        open: None,
                    },
                    None => DraftTail::Entered(next),
                };
                (to_enter, tail)
            }
            None => {
                let (to_enter, excess) = split_pending(pending)?;
                (
                    to_enter,
                    DraftTail::Trailing {
                        pending: excess,
                        open: Some(OpenFeature::Host(last)),
                    },
                )
            }
        };
        self.tail = next_tail;
        let draft_from = draft_from.saturating_sub(self.skipped);
        match to_enter {
            Some(pairs) => self.enter(request, pairs, HeadPhase::Priming { draft_from }, &[]),
            None => Ok(MethodEffects::default()),
        }
    }

    fn propose(&mut self, _: RequestId, _: &[SelectSpec]) -> Propose {
        unreachable!("a head decoding in front passes proposes nothing")
    }

    /// Level with the target, having entered the pending token, the round
    /// is its grant's pass: a front pass entering the head behind it from
    /// its position, or a verify pass entering nothing. Trailing it, the
    /// round is the head transaction entering every pair the head lacks,
    /// the last the pending token's (with the open feature that selected
    /// it, or a verify pass's last accepted pair), and drafting the next
    /// chain from it, a proposal per `selects`; it leaves the head level.
    fn front(
        &mut self,
        request: RequestId,
        pending: TokenId,
        grant: FrontGrant,
        selects: &[SelectSpec],
    ) -> Result<FrontEntry, String> {
        match self.round {
            // An abandoned target pass leaves Pass { .. } without mutating position
            // or tail; starting a new round supersedes it.
            FrontRound::Idle | FrontRound::Pass { .. } => {}
            FrontRound::Head(_) => return Err("MTP already has an unresolved head transaction".into()),
        }
        // Launch-wide depth-0 plain pass: zero guesses will be consumed, so skip
        // launching the head chain (and any pending catch-up) behind this pass.
        // State mutations happen in `observe` so an abandoned pass stays checkpointable.
        if matches!(grant, FrontGrant::Plain) {
            if let Some(device) = &self.pending_device {
                if device.tokens.last() != Some(&pending) {
                    return Err("MTP trails a decode with no pair of its pending token to enter".into());
                }
            } else {
                match &self.tail {
                    DraftTail::Entered(token) if *token != pending => {
                        return Err("MTP entered another successor than the pending token".into());
                    }
                    DraftTail::Trailing {
                        pending: Some(pairs),
                        open: None,
                    } if pairs.tokens.last() != Some(&pending) => {
                        return Err("MTP trails a decode with no pair of its pending token to enter".into());
                    }
                    _ => {}
                }
            }
            self.round = FrontRound::Pass {
                form: PassForm::Plain,
                anchor: pending,
            };
            return Ok(FrontEntry::Plain);
        }
        if let Some(device) = self.pending_device.take() {
            if device.tokens.last() != Some(&pending) {
                return Err("MTP trails a decode with no pair of its pending token to enter".into());
            }
            let draft_entry_cap = self.draft_entry_cap(selects.len());
            if device.tokens.len() > draft_entry_cap {
                let rows = device
                    .features
                    .read_rows_to_host(device.tokens.len())
                    .map_err(|error| error.to_string())?;
                let pairs = PendingRows::joined(None, device.tokens, rows)?;
                let flush_len = match self.max_entry_rows {
                    Some(cap) => (pairs.tokens.len() - 1).min(cap),
                    None => pairs.tokens.len() - 1,
                };
                let (to_enter, remainder) = pairs.split_prefix(flush_len)?;
                self.tail = DraftTail::Trailing {
                    pending: remainder,
                    open: None,
                };
                return Ok(FrontEntry::Pending(
                    self.enter(request, to_enter, HeadPhase::Generation, &[])?
                        .operations,
                ));
            }
            self.tail = DraftTail::Entered(pending);
            return Ok(FrontEntry::Pending(
                self.enter_device(request, device.tokens, device.features, HeadPhase::Generation, selects)?
                    .operations,
            ));
        }
        match &self.tail {
            DraftTail::Entered(token) if *token == pending => {
                let (form, entry) = match grant {
                    FrontGrant::Plain => unreachable!("handled above"),
                    FrontGrant::UpTo(_) | FrontGrant::Exactly(_) => (
                        PassForm::Front,
                        FrontEntry::Chain(ChainEntry {
                            position: self.position,
                        }),
                    ),
                    FrontGrant::Verify(_) | FrontGrant::Mixed { .. } => (PassForm::Verify, FrontEntry::Verify),
                };
                self.round = FrontRound::Pass { form, anchor: pending };
                return Ok(entry);
            }
            DraftTail::Entered(_) => return Err("MTP entered another successor than the pending token".into()),
            // Re-entering drafting/verifying after skipped depth-0 plain passes:
            // no pending pairs exist, so re-anchor from the next target pass.
            DraftTail::Trailing {
                pending: None,
                open: None,
            } if self.skipped > 0 => {
                let (form, entry) = match grant {
                    FrontGrant::Plain => unreachable!("handled above"),
                    FrontGrant::UpTo(_) | FrontGrant::Exactly(_) => (
                        PassForm::Front,
                        FrontEntry::Chain(ChainEntry {
                            position: self.position,
                        }),
                    ),
                    FrontGrant::Verify(_) | FrontGrant::Mixed { .. } => (PassForm::Verify, FrontEntry::Verify),
                };
                self.round = FrontRound::Pass { form, anchor: pending };
                return Ok(entry);
            }
            DraftTail::Trailing { .. } => {}
        }
        let DraftTail::Trailing { pending: pairs, open } =
            std::mem::replace(&mut self.tail, DraftTail::EMPTY)
        else {
            unreachable!("matched above");
        };
        let pairs = match (pairs, open) {
            (pairs, Some(OpenFeature::Host(rows))) => PendingRows::joined(pairs, vec![pending], rows)?,
            (Some(pairs), None) if pairs.tokens.last() == Some(&pending) => pairs,
            _ => return Err("MTP trails a decode with no pair of its pending token to enter".into()),
        };
        let draft_entry_cap = self.draft_entry_cap(selects.len());
        if pairs.tokens.len() > draft_entry_cap {
            let flush_len = match self.max_entry_rows {
                Some(cap) => (pairs.tokens.len() - 1).min(cap),
                None => pairs.tokens.len() - 1,
            };
            let (to_enter, remainder) = pairs.split_prefix(flush_len)?;
            self.tail = DraftTail::Trailing {
                pending: remainder,
                open: None,
            };
            return Ok(FrontEntry::Pending(
                self.enter(request, to_enter, HeadPhase::Generation, &[])?
                    .operations,
            ));
        }
        self.tail = DraftTail::Entered(pending);
        Ok(FrontEntry::Pending(
            self.enter(request, pairs, HeadPhase::Generation, selects)?
                .operations,
        ))
    }

    fn trails(&self) -> bool {
        self.pending_device.is_some()
            || matches!(
                self.tail,
                DraftTail::Trailing { pending: Some(_), .. }
                    | DraftTail::Trailing { open: Some(_), .. }
            )
    }

    fn can_front(&self) -> bool {
        self.trails()
            || (self.skipped > 0
                && matches!(
                    self.tail,
                    DraftTail::Trailing {
                        pending: None,
                        open: None,
                    }
                ))
    }

    /// A pass committed from the token the head entered. A plain depth-0 pass
    /// skipped head entry (`skipped` advances). A front pass committed its
    /// exact row alone, and its head launch entered the pass's selection with
    /// the exact row's feature on the device: the head moves one row. A verify
    /// pass committed its exact row and the guesses that stood: each committed
    /// row's feature selected the token after it (the next accepted input, or
    /// the pass's successor after the last), and those pairs trail the head
    /// until the next round enters them.
    fn observe(
        &mut self,
        _: RequestId,
        verification: Verification<'_>,
        reader: &mut dyn FeatureReader,
    ) -> Result<MethodEffects, String> {
        let (form, anchor) = match self.round {
            FrontRound::Pass { form, anchor } => (form, anchor),
            FrontRound::Head(_) => return Err("MTP already has an unresolved head transaction".into()),
            FrontRound::Idle => return Err("MTP observes no pass it started".into()),
        };
        let accepted = verification.accepted;
        if verification.inputs.first() != Some(&anchor)
            || accepted < 1
            || accepted > verification.inputs.len()
        {
            return Err("a pass commits from the token MTP entered".into());
        }
        match form {
            PassForm::Plain => {
                if accepted != 1 || verification.inputs.len() != 1 {
                    return Err("a plain pass commits its exact row alone".into());
                }
                self.summary.plain_rounds += 1;
                self.summary.total_committed += 1;
                let dropped_device = self.pending_device.take().map_or(0, |d| d.tokens.len());
                let dropped_tail = std::mem::replace(&mut self.tail, DraftTail::EMPTY).rows();
                self.skipped = self
                    .skipped
                    .checked_add(dropped_device + dropped_tail + 1)
                    .ok_or("MTP skipped count exhausted")?;
            }
            PassForm::Front => {
                if accepted != 1 || verification.inputs.len() != 1 {
                    return Err("a front pass commits its exact row alone".into());
                }
                self.summary.neural_rounds += 1;
                self.summary.total_committed += 1;
                self.position = self
                    .position
                    .checked_add(1)
                    .ok_or("MTP head position exhausted")?;
                self.tail = DraftTail::Entered(verification.next);
            }
            PassForm::Verify => {
                self.summary.neural_rounds += 1;
                self.summary.total_committed += accepted as u64;
                self.summary.total_verified += verification.inputs.len().saturating_sub(1) as u64;
                self.summary.total_accepted += accepted.saturating_sub(1) as u64;
                let features = verification
                    .features
                    .ok_or("a verify pass publishes its rows' features")?;
                let mut tokens = verification.inputs[1..accepted].to_vec();
                tokens.push(verification.next);
                if features.is_device_backed() {
                    // Keep the target's output features on the device (zero D2H
                    // copy) until the immediately following `Operation::Head`
                    // consumes them directly via `HeadConditioning::Features`.
                    self.pending_device = Some(DevicePending { tokens, features });
                    self.tail = DraftTail::EMPTY;
                } else {
                    let rows = DrafterState::read(reader, features, 0, accepted)?;
                    self.tail = DraftTail::Trailing {
                        pending: Some(PendingRows::joined(None, tokens, rows)?),
                        open: None,
                    };
                }
            }
        }
        self.round = FrontRound::Idle;
        Ok(MethodEffects::default())
    }

    fn reconcile(&mut self, operation: &Operation, outcome: Outcome) -> Result<(), String> {
        let transaction = match std::mem::replace(&mut self.round, FrontRound::Idle) {
            FrontRound::Head(transaction) => transaction,
            other => {
                self.round = other;
                return Err("MTP has no pending head transaction".into());
            }
        };
        let drafted = transaction.reconcile(operation, outcome)?;
        self.position = self
            .position
            .checked_add(drafted.entered)
            .ok_or("MTP head position exhausted")?;
        Ok(())
    }

    /// Its position and tail; a verify pass's last accepted pair holds the
    /// sampled successor, past the retained prefix, so its feature is
    /// exported open and each restored request enters its own successor.
    fn checkpoint(&self) -> Result<MethodCheckpoint, MethodCheckpointError> {
        match self.round {
            // An abandoned target pass leaves Pass { .. } without mutating position
            // or tail, so the head state is still resolved and checkpointable.
            FrontRound::Idle | FrontRound::Pass { .. } => {}
            FrontRound::Head(_) => return Err(MethodCheckpointError::Unresolved),
        }
        let tail = if let Some(device) = &self.pending_device {
            let rows = device
                .features
                .read_rows_to_host(device.tokens.len())
                .map_err(|_| MethodCheckpointError::Unresolved)?;
            let pending = PendingRows::joined(None, device.tokens.clone(), rows)
                .map_err(|_| MethodCheckpointError::Unresolved)?;
            let (pending, last) = pending.opened();
            DraftTail::Trailing {
                pending,
                open: Some(OpenFeature::Host(last)),
            }
        } else {
            match &self.tail {
                DraftTail::Trailing {
                    pending: Some(pending),
                    open: None,
                } => {
                    let (pending, last) = pending.clone().opened();
                    DraftTail::Trailing {
                        pending,
                        open: Some(OpenFeature::Host(last)),
                    }
                }
                tail => tail.clone(),
            }
        };
        Ok(MethodCheckpoint::Mtp(DraftCheckpoint {
            position: self.position,
            tail,
            skipped: self.skipped,
        }))
    }

    fn evict(&mut self) {
        self.position = 0;
        self.skipped = 0;
        self.tail = DraftTail::EMPTY;
        self.pending_device = None;
        self.round = FrontRound::Idle;
    }

    fn reclaimable(&self) -> u64 {
        self.tail.host_bytes() as u64
    }
}
