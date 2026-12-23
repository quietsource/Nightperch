use crate::{
    accept_prefix, verification_selects, Constraint, Demand, MethodRequirements, Sampling,
    SelectSpec, Shaping, TokenId, WorkKind,
};
use perchcore_executor::{AheadVerdict, ChainEntry, ConditioningRef, FrontRow, Guess, Operation, PhysicalDecision, Priming, RequestId, RowResult, Rows, Selected, TwoRowDecode};
use std::collections::BTreeSet;

#[derive(Clone, Debug, PartialEq)]
pub struct RoundForward {
    pub kind: WorkKind,
    pub tokens: Vec<TokenId>,
    pub demand: Demand,
    /// One selection row per input row a decision may accept, for
    /// Decode/Verify.
    pub selects: Vec<SelectSpec>,
    pub committed: usize,
    /// A prompt chunk's drafter entry, drafted behind the chunk.
    pub prime: Option<Priming>,
    /// Its front rows, its last token rows by depth (`Operation::Forward`'s
    /// `front`).
    pub front: Vec<FrontRow>,
    /// Its entry into the MTP head behind it, of a sequence decoding in
    /// front passes (`Operation::Forward`'s `chain`).
    pub chain: Option<ChainEntry>,
}

impl RoundForward {
    pub fn into_operation(
        self,
        request: RequestId,
        position: usize,
        conditioning: Option<ConditioningRef>,
    ) -> Result<Operation, String> {
        let operation = Operation::Forward {
            request,
            kind: self.kind,
            tokens: self.tokens,
            position,
            conditioning,
            demand: self.demand,
            select: self.selects,
            committed: self.committed,
            prime: self.prime,
            front: self.front,
            chain: self.chain,
        };
        operation.validate().map_err(|error| error.to_string())?;
        Ok(operation)
    }

    /// The samples its round is reconciled by ([`RoundState::reconcile`]),
    /// from its outcome's `rows` (the rows a decision may accept, never a
    /// front row's): each selected row's token, in row order. The one
    /// reading of a forward's selections, the scheduler's and the
    /// evaluation harness's alike.
    pub fn samples(&self, rows: &[RowResult]) -> Result<Vec<TokenId>, String> {
        if rows.len() != self.tokens.len() - self.front.len() {
            return Err("target round returned the wrong number of rows".into());
        }
        let selected = rows.iter().filter_map(|row| row.selected).collect::<Vec<_>>();
        if selected.len() != self.selects.len() {
            return Err(match self.selects.is_empty() {
                true => "non-selecting target round returned an unexpected sample".into(),
                false => "target round selection count differs from its rows".into(),
            });
        }
        selected.into_iter().map(selected_token).collect()
    }
}

/// A row's selected token, or why its sampling selected none.
fn selected_token(selected: Selected) -> Result<TokenId, String> {
    match selected {
        Selected::Token(token) => Ok(token),
        Selected::Empty => Err("sampling distribution is empty".into()),
        Selected::NonFinite => Err("sampling distribution is nonfinite".into()),
        Selected::Declined => Err("target sampling cannot decline".into()),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoundAcceptance {
    pub inputs: Vec<TokenId>,
    pub emitted: Vec<TokenId>,
    pub committed_rows: usize,
    pub proposed: usize,
    pub accepted_proposals: usize,
    pub method_update: MethodUpdate,
    /// How the pass's guessed rows fared, for the executor's reads ahead.
    /// Empty of any round that is not a pass.
    pub verdict: AheadVerdict,
}

impl RoundAcceptance {
    /// The decision the executor reconciles the round's outcome by: its
    /// committed rows and its verdict, moved. The one constructor of a
    /// round's decision, generation's and the evaluation harness's alike.
    pub fn decision(self) -> PhysicalDecision {
        PhysicalDecision { accepted_rows: self.committed_rows, ahead: self.verdict }
    }

    /// Leave the chain its outcome guessed (`guesses`, `Outcome::Forward`'s:
    /// empty of a round that made none) to the sequence's front-row decode
    /// (`two_row`), the next pass's front tokens: the one advance of a
    /// front-row decode, generation's and the evaluation harness's alike. A
    /// sequence not decoding in front passes (none) runs no front row,
    /// whatever its rounds guess.
    pub fn advance(&self, two_row: Option<&mut TwoRowDecode>, guesses: Vec<Guess>) {
        if let Some(decode) = two_row {
            decode.guessed(guesses);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MethodUpdate {
    None,
    Prime,
    Observe,
}

#[derive(Clone, Debug, PartialEq)]
enum RoundKind {
    Progress {
        emitted: Vec<TokenId>,
        method_update: MethodUpdate,
    },
    Forced {
        emitted: Vec<TokenId>,
    },
    /// A decode pass: its exact row, then its rows ahead, each checked
    /// against the selection of the row before it.
    Pass {
        rows: Rows,
    },
}

/// A host round suspended across target execution. It owns every immutable
/// control row required to validate the returned per-row samples.
#[derive(Clone, Debug, PartialEq)]
pub struct RoundState {
    forward: RoundForward,
    kind: RoundKind,
}

impl RoundState {
    /// A prompt or replay chunk of `tokens` at `position`; the chunk closing
    /// the prompt selects or forces its successor, and of a sequence decoding
    /// in front passes enters the head behind its drafter entry (`chain`).
    #[allow(clippy::too_many_arguments)]
    pub fn progress(
        kind: WorkKind,
        tokens: Vec<TokenId>,
        position: usize,
        emitted: Vec<TokenId>,
        select: Option<SelectSpec>,
        prime: Option<Priming>,
        chain: Option<ChainEntry>,
        requirements: MethodRequirements,
    ) -> Result<Self, String> {
        if tokens.is_empty()
            || !matches!(kind, WorkKind::Prefill | WorkKind::Replay)
            || (kind == WorkKind::Replay && (!emitted.is_empty() || select.is_some()))
            || (!emitted.is_empty() && select.is_some())
            || emitted.len() > 1
        {
            return Err("invalid prefill or replay round".into());
        }
        // Only the chunk closing the prompt selects or forces a token.
        let closing = select.is_some() || !emitted.is_empty();
        let demand = requirements.prefill_demand
            | if closing {
                requirements.closing_demand
            } else {
                Demand::NONE
            }
            | if select.is_some() {
                Demand::SELECT
            } else {
                Demand::NONE
            };
        let round = Self {
            forward: RoundForward {
                kind,
                committed: tokens.len(),
                tokens,
                demand,
                selects: select.into_iter().collect(),
                prime,
                front: Vec::new(),
                chain,
            },
            kind: RoundKind::Progress {
                emitted,
                method_update: if matches!(kind, WorkKind::Prefill | WorkKind::Replay) {
                    MethodUpdate::Prime
                } else {
                    MethodUpdate::None
                },
            },
        };
        round
            .forward
            .clone()
            .into_operation(RequestId(0), position, None)?;
        Ok(round)
    }

    pub fn proposal_limit(
        allowance: usize,
        remaining: usize,
        output_credit: usize,
        method_is_plain: bool,
    ) -> usize {
        if method_is_plain {
            return 0;
        }
        allowance
            .min(remaining)
            .min(output_credit)
            .saturating_sub(1)
    }

    /// A decode pass of `rows` behind the accepted history, whose pending
    /// token is `pending` ([`Rows::tokens`]): each row selects the token
    /// after it, with the rows ahead before it as history, publishing its
    /// features where `demand` demands them. A plain decode, a verification
    /// of proposals or a front pass; of a sequence decoding in front passes,
    /// entering the head behind it (`chain`).
    #[allow(clippy::too_many_arguments)]
    pub fn pass(
        pending: TokenId,
        rows: Rows,
        generated_position: usize,
        accepted_history: &[TokenId],
        constraint: Option<&dyn Constraint>,
        sampling: Sampling,
        shaping: Shaping,
        seed: u64,
        demand: Demand,
        chain: Option<ChainEntry>,
    ) -> Result<Self, String> {
        let tokens = rows.tokens(pending);
        let mut selects = verification_selects(
            generated_position,
            accepted_history,
            &tokens[1..],
            constraint,
            sampling,
            shaping,
            seed,
        )?;
        let front = selects
            .split_off(1 + rows.acceptable().len())
            .into_iter()
            .zip(rows.front_kinds())
            .map(|(select, kind)| FrontRow { select, kind })
            .collect::<Vec<_>>();
        assert_eq!(front.len(), rows.front_rows(), "a select for each front row");
        Ok(Self {
            forward: RoundForward {
                kind: match rows.acceptable().is_empty() {
                    true => WorkKind::Decode,
                    false => WorkKind::Verify,
                },
                tokens,
                demand: Demand::SELECT | demand,
                selects,
                committed: 1,
                prime: None,
                front,
                chain,
            },
            kind: RoundKind::Pass { rows },
        })
    }

    pub fn forced(
        anchor: TokenId,
        forced: Vec<TokenId>,
        requirements: MethodRequirements,
    ) -> Result<Self, String> {
        if forced.is_empty() {
            return Err("forced round requires at least one accepted token".into());
        }
        let mut tokens = Vec::with_capacity(forced.len());
        tokens.push(anchor);
        tokens.extend_from_slice(&forced[..forced.len() - 1]);
        let committed = tokens.len();
        Ok(Self {
            forward: RoundForward {
                // M6.2 defines forced work as a committed Decode forward with
                // no selection.
                kind: WorkKind::Decode,
                tokens,
                demand: requirements.verify_demand & Demand::FEATURES,
                selects: Vec::new(),
                committed,
                prime: None,
                front: Vec::new(),
                chain: None,
            },
            kind: RoundKind::Forced { emitted: forced },
        })
    }

    pub fn forward(&self) -> &RoundForward {
        &self.forward
    }

    /// Maximum tokens this round can accept after its target work completes.
    /// Selection rows alone do not account for constrained forced tokens or
    /// tokens emitted while a prefill round advances.
    pub fn publication_bound(&self) -> usize {
        match &self.kind {
            RoundKind::Progress { emitted, .. } | RoundKind::Forced { emitted } => {
                emitted.len() + self.forward.selects.len()
            }
            RoundKind::Pass { .. } => self.forward.selects.len(),
        }
    }

    /// The round's acceptance of `samples`, one per row it selects in row
    /// order: the rows a decision may accept, then its front rows. A pass's
    /// rows ahead are guesses checked against the selection of the row
    /// before each: its acceptable rows commit as far as acceptance takes
    /// them (`accept_prefix`), the selection of the last row committed is
    /// emitted after them, and a front row's guess stood or not.
    pub fn reconcile(
        self,
        samples: &[TokenId],
        stops: &BTreeSet<TokenId>,
    ) -> Result<RoundAcceptance, String> {
        match self.kind {
            RoundKind::Progress {
                mut emitted,
                method_update,
            } => {
                let selecting = !self.forward.selects.is_empty();
                if samples.len() != usize::from(selecting) {
                    return Err("progress round returned the wrong number of samples".into());
                }
                if selecting {
                    emitted.push(samples[0]);
                }
                Ok(RoundAcceptance {
                    inputs: self.forward.tokens.clone(),
                    committed_rows: self.forward.tokens.len(),
                    proposed: 0,
                    accepted_proposals: 0,
                    emitted,
                    method_update,
                    verdict: AheadVerdict::default(),
                })
            }
            RoundKind::Forced { emitted } => {
                if !samples.is_empty() {
                    return Err("forced round returned unexpected selections".into());
                }
                Ok(RoundAcceptance {
                    inputs: self.forward.tokens,
                    committed_rows: emitted.len(),
                    proposed: 0,
                    accepted_proposals: 0,
                    emitted,
                    method_update: MethodUpdate::Observe,
                    verdict: AheadVerdict::default(),
                })
            }
            RoundKind::Pass { rows } => {
                // Every row selects but a front row, whose selection is spent
                // on the next guess (`guess_chain`).
                if samples.len() != rows.row_count() - rows.front_rows() {
                    return Err("a pass returned the wrong number of samples".into());
                }
                let acceptable = rows.acceptable();
                // Each guess, a row ahead's token, is checked against the
                // selection of the row before it.
                let verdict = AheadVerdict::new(&rows, samples);
                let accepted = accept_prefix(acceptable, samples, stops)?;
                let mut emitted = acceptable[..accepted].to_vec();
                emitted.push(samples[accepted]);
                Ok(RoundAcceptance {
                    inputs: self.forward.tokens[..1 + acceptable.len()].to_vec(),
                    committed_rows: 1 + accepted,
                    proposed: acceptable.len(),
                    accepted_proposals: accepted,
                    emitted,
                    method_update: MethodUpdate::Observe,
                    verdict,
                })
            }
        }
    }
}
