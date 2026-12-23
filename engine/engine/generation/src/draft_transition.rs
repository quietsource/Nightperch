//! Device-free geometry of target-conditioned drafter operations.
//!
//! The method owns state transitions: the boundary a drafter settles at, the
//! head transaction a proposal or maintenance submits, and the boundary each
//! reconciles to.

/// The most complete pairs an own-history drafter holds while its rounds
/// draft nothing. Entering pairs is the drafter's work alone, so it waits
/// for the round that drafts next (`catching_up`), and a round drafting
/// nothing stays an ordinary decode; past this many pairs a round enters
/// them anyway, so the pairs held stay bounded. A catch-up transaction is
/// one launch of at most this many rows.
pub const CATCH_UP_ROWS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftHistory {
    Own,
    Target,
}

/// A physical drafter transaction, including zero-proposal maintenance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftHeadCall {
    pub entry_rows: usize,
    pub generated: usize,
    pub position: usize,
}

/// A settled method boundary, without features, tokens or device ownership.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftRoundState {
    history: DraftHistory,
    entry_bound: usize,
    position: usize,
    pending_rows: usize,
    open_row: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftTargetTransition {
    /// State after target features are appended, before maintenance submits.
    pub appended: DraftRoundState,
    pub maintenance: Option<DraftHeadCall>,
    /// Boundary after any maintenance has successfully reconciled.
    pub successor: DraftRoundState,
}

impl DraftRoundState {
    pub fn new(
        history: DraftHistory,
        entry_bound: usize,
        position: usize,
        pending_rows: usize,
        open_row: bool,
    ) -> Result<Self, String> {
        if entry_bound == 0 {
            return Err("drafter entry bound must be positive".into());
        }
        if history == DraftHistory::Target && (pending_rows > 1 || open_row) {
            return Err("target-reading drafter has an invalid boundary".into());
        }
        let state = Self {
            history,
            entry_bound,
            position,
            pending_rows,
            open_row,
        };
        state.target_position()?;
        Ok(state)
    }

    pub fn position(self) -> usize {
        self.position
    }
    pub fn pending_rows(self) -> usize {
        self.pending_rows
    }

    pub fn target_position(self) -> Result<usize, String> {
        match self.history {
            DraftHistory::Target => Ok(self.position),
            DraftHistory::Own => self
                .position
                .checked_add(self.pending_rows)
                .and_then(|position| position.checked_add(usize::from(self.open_row)))
                .ok_or_else(|| "drafter target position exhausted".into()),
        }
    }

    /// Advance only rows that the physical head has successfully entered.
    pub fn entered(self, rows: usize) -> Result<Self, String> {
        let position = match self.history {
            DraftHistory::Own => self
                .position
                .checked_add(rows)
                .ok_or_else(|| "drafter position exhausted".to_owned())?,
            DraftHistory::Target => self.position,
        };
        Ok(Self { position, ..self })
    }

    /// Describe a proposal and its reconciled boundary. Zero proposals submit
    /// no head; their target may still cause maintenance afterward.
    pub fn proposing(self, generated: usize) -> Result<(Option<DraftHeadCall>, Self), String> {
        if generated == 0 {
            return Ok((None, self));
        }
        if generated >= self.entry_bound
            || self.pending_rows == 0
            || self.pending_rows > self.entry_bound
            || self.open_row
        {
            return Err("drafter proposal does not fit its settled boundary".into());
        }
        let call = DraftHeadCall {
            entry_rows: self.pending_rows,
            generated,
            position: self.position,
        };
        let successor = self.entered(self.pending_rows)?;
        Ok((
            Some(call),
            Self {
                pending_rows: 0,
                ..successor
            },
        ))
    }

    /// The pairs to enter before a round drafts: every pending pair but the
    /// anchor, when they are more than a drafting transaction admits.
    pub fn catching_up(self) -> (Option<DraftHeadCall>, Self) {
        if self.pending_rows <= self.entry_bound || self.open_row {
            return (None, self);
        }
        self.flushing(1)
    }

    /// The most pairs this drafter holds while it drafts nothing.
    fn held_bound(self) -> usize {
        self.entry_bound.max(CATCH_UP_ROWS)
    }

    /// Complete pairs only: an open feature has no successor token to enter.
    /// The returned state has removed the submitted rows but has not yet
    /// advanced their physical position.
    pub fn flushing(self, keep: usize) -> (Option<DraftHeadCall>, Self) {
        if self.history == DraftHistory::Target || self.pending_rows <= keep {
            return (None, self);
        }
        let call = DraftHeadCall {
            entry_rows: self.pending_rows - keep,
            generated: 0,
            position: self.position,
        };
        (
            Some(call),
            Self {
                pending_rows: keep,
                ..self
            },
        )
    }

    pub fn observed(self, accepted: usize) -> Result<DraftTargetTransition, String> {
        if accepted == 0 {
            return Err("drafter accepted prefix must be nonempty".into());
        }
        let appended = match self.history {
            DraftHistory::Target => Self {
                position: self
                    .position
                    .checked_add(accepted)
                    .ok_or_else(|| "drafter position exhausted".to_owned())?,
                pending_rows: 1,
                ..self
            },
            DraftHistory::Own => Self {
                pending_rows: self
                    .pending_rows
                    .checked_add(usize::from(self.open_row))
                    .and_then(|rows| rows.checked_add(accepted))
                    .ok_or_else(|| "drafter pending rows exhausted".to_owned())?,
                open_row: false,
                ..self
            },
        };
        appended.target_position()?;
        let (maintenance, remaining) = if appended.history == DraftHistory::Own
            && appended.pending_rows > appended.held_bound()
        {
            appended.flushing(1)
        } else {
            (None, appended)
        };
        let successor = match maintenance {
            Some(call) => remaining.entered(call.entry_rows)?,
            None => remaining,
        };
        Ok(DraftTargetTransition {
            appended,
            maintenance,
            successor,
        })
    }
}
