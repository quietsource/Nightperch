use crate::{ClassError, ClassLimits, Demand, LaunchClass};
use std::{fmt, sync::Arc};

pub const HISTORY_WIDTH: usize = 64;
pub const SHAPING_WIDTH: usize = 8;

/// One sampler invocation. The packed representation is the six-word draw
/// record consumed by selection kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Draw {
    pub kind: DrawKind,
    pub seed: u64,
    pub position: u64,
    pub domain: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum DrawKind {
    Greedy = 0,
    Categorical = 1,
}

/// The eight f32 values consumed by the shaping kernel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shaping {
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub flags: u32,
}

impl Default for Shaping {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            flags: 0,
        }
    }
}

impl Shaping {
    /// The validated control values a selection uploads for `shape_rows`.
    pub fn params(self) -> Result<[f32; SHAPING_WIDTH], PackError> {
        Ok(self.words()?.map(f32::from_bits))
    }

    fn words(self) -> Result<[u32; SHAPING_WIDTH], PackError> {
        let finite = [
            self.temperature,
            self.top_p,
            self.min_p,
            self.repetition_penalty,
            self.presence_penalty,
            self.frequency_penalty,
        ]
        .into_iter()
        .all(f32::is_finite);
        // top_k and flags are represented exactly in an f32 control tensor.
        const MAX_EXACT_F32_INTEGER: u32 = 1 << 24;
        let ranges_valid = self.temperature >= 0.0
            && 0.0 < self.top_p
            && self.top_p <= 1.0
            && (0.0..=1.0).contains(&self.min_p)
            && self.repetition_penalty > 0.0;
        if !(finite && ranges_valid)
            || self.top_k > MAX_EXACT_F32_INTEGER
            || self.flags > MAX_EXACT_F32_INTEGER
        {
            return Err(PackError::InvalidShaping);
        }
        Ok([
            self.temperature.to_bits(),
            (self.top_k as f32).to_bits(),
            self.top_p.to_bits(),
            self.min_p.to_bits(),
            self.repetition_penalty.to_bits(),
            self.presence_penalty.to_bits(),
            self.frequency_penalty.to_bits(),
            (self.flags as f32).to_bits(),
        ])
    }
}

/// Selection controls attached to a row carrying `Demand::SELECT`.
#[derive(Clone, Debug, PartialEq)]
pub struct Select {
    pub draw: Draw,
    /// One packed vocabulary mask, or `None` for an unconstrained row. The
    /// mask is shared with its producer, never copied into the batch.
    pub mask: Option<Arc<[u32]>>,
    pub shaping: Shaping,
    /// Recent accepted tokens, oldest to newest. Missing entries are padded
    /// with -1 on the right.
    pub history: Vec<i32>,
}

/// A logical model row. Rows remain in the order supplied inside their slot.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub token: i32,
    pub coordinates: [i32; 4],
    /// One entry per history domain of the slot's store, in domain order.
    /// Every row of a batch has the same number.
    pub histories: Vec<RowHistory>,
    pub demand: Demand,
    pub select: Option<Select>,
}

/// A row's history in one history domain.
#[derive(Clone, Debug, PartialEq)]
pub struct RowHistory {
    /// Prepared history ranges this row reads: accepted history and, for
    /// compressed causal target attention, earlier reserved destinations.
    /// Each range stays within one slab.
    pub visible: Vec<[i32; 2]>,
    /// The first row of its slot, by offset in the slot, whose fresh history
    /// this row reads: 0 unless the domain's window starts inside the slot.
    pub fresh_start: i32,
    /// For a media row attending its whole span bidirectionally, the offset
    /// in its slot after the span's last row: it reads the fresh rows up to
    /// there. A causal row reads the fresh rows through itself.
    pub bidirectional_end: Option<i32>,
    /// The domain row this row's history is written to, or -1.
    pub destination: i32,
}

/// Ascending visible spans with adjacent spans merged.
pub fn coalesce_spans(spans: &[[i32; 2]]) -> Vec<[i32; 2]> {
    let mut merged: Vec<[i32; 2]> = Vec::with_capacity(spans.len());
    for &span in spans {
        match merged.last_mut() {
            Some(previous) if previous[1] == span[0] => previous[1] = span[1],
            _ => merged.push(span),
        }
    }
    merged
}

/// One history domain's row tables: per row its visible ranges, its fresh
/// batch rows `[start, end)` and its destination.
#[derive(Clone, Debug, PartialEq)]
pub struct HistoryTables {
    pub visible: Vec<Vec<[i32; 2]>>,
    pub fresh: Vec<[i32; 2]>,
    pub destinations: Vec<i32>,
}

/// A request-local run of rows. Slots are packed in scheduler order.
/// Recurrent entries read the slot's state from version (`bank`,
/// `previous_tape`): the bank's state advanced by that many of its tape rows.
/// They publish the state after the first `stop` rows to bank
/// `following_bank` and record the rows after `stop` on its tape. A
/// successor is never the zero seed (bank 0), any slot's bank, or another
/// slot's successor.
///
/// A slot's last `front` rows are front rows, a pass's rows that only run
/// ahead (`Rows`), such as a two-row decode pass's provisional row: they
/// follow `stop` and are never accepted (only the slot's rows before them
/// may be), and in the decode form they read only the experts their step
/// holds. A slot has a committed row before its front rows (`stop` >= 1).
#[derive(Clone, Debug, PartialEq)]
pub struct Slot {
    pub rows: Vec<Row>,
    pub bank: i32,
    pub previous_tape: i32,
    pub following_bank: i32,
    pub stop: i32,
    pub front: usize,
}

/// Fully padded logical row tables.
#[derive(Clone, Debug, PartialEq)]
pub struct PackedRowTables {
    pub class: LaunchClass,
    pub actual_rows: usize,
    pub actual_slots: usize,
    pub slots: usize,
    pub mask_words: usize,
    pub mask_count: usize,
    pub tokens: Vec<i32>,
    pub coordinates: Vec<[i32; 4]>,
    /// One table set per history domain, in domain order.
    pub histories: Vec<HistoryTables>,
    pub row_slots: Vec<i32>,
    pub demand: Vec<u32>,
    pub segments: Vec<[i32; 2]>,
    pub bank: Vec<i32>,
    pub previous_tape: Vec<i32>,
    pub following_bank: Vec<i32>,
    pub stop: Vec<i32>,
    /// Per row, whether it is a front row (`Slot::front`).
    pub front: Vec<bool>,
    pub plane_base: Vec<i32>,
    pub out_rows: Vec<i32>,
    pub select_rows: Vec<i32>,
    pub draws: Vec<[u32; 6]>,
    /// Per selected row, its index in `masks`, or -1 when unconstrained.
    pub mask_rows: Vec<i32>,
    pub masks: Vec<Arc<[u32]>>,
    pub shaping: Vec<[f32; SHAPING_WIDTH]>,
    pub history: Vec<[i32; HISTORY_WIDTH]>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PackError {
    Class(ClassError),
    EmptySlot {
        slot: usize,
    },
    IntegerOverflow(&'static str),
    InvalidBank {
        slot: usize,
        bank: i32,
    },
    InvalidFollowingBank {
        slot: usize,
        bank: i32,
        following_bank: i32,
    },
    /// A negative read tape, or a publication point outside the slot's rows
    /// before its front rows.
    InvalidRecurrentVersion {
        slot: usize,
        previous_tape: i32,
        stop: i32,
    },
    InvalidToken {
        row: usize,
        token: i32,
    },
    InvalidCoordinates {
        row: usize,
        coordinates: [i32; 4],
    },
    InvalidDestination {
        row: usize,
        destination: i32,
    },
    /// A row whose history domain count differs from the batch's first row.
    HistoryDomains {
        row: usize,
        expected: usize,
        actual: usize,
    },
    /// A fresh span that does not hold the row itself within its slot.
    InvalidFreshSpan {
        row: usize,
        fresh: [i32; 2],
    },
    InvalidVisibleRange {
        row: usize,
        range: [i32; 2],
    },
    OverlappingVisibleRanges {
        row: usize,
    },
    SelectMismatch {
        row: usize,
    },
    InvalidDrawDomain {
        row: usize,
        domain: u32,
    },
    InvalidMaskWidth {
        row: usize,
        expected: usize,
        actual: usize,
    },
    HistoryTooLong {
        row: usize,
        actual: usize,
    },
    InvalidShaping,
    InvalidHeadDemand {
        row: usize,
        demand: Demand,
    },
    /// A head slot whose proposal or chained row count differs from the
    /// batch's step count.
    HeadSteps {
        slot: usize,
    },
    /// A front head slot that is not one committed row then its front rows,
    /// each with a selection.
    FrontSlot {
        slot: usize,
    },
    /// A token row of the step queued behind a front batch that continues
    /// no slot of it.
    FrontContinuation {
        row: usize,
    },
    EmptyVocabulary,
}

impl fmt::Display for PackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Class(error) => error.fmt(f),
            Self::EmptySlot { slot } => write!(f, "slot {slot} has no rows"),
            Self::IntegerOverflow(field) => {
                write!(f, "{field} does not fit the row-table representation")
            }
            Self::InvalidBank { slot, bank } => write!(f, "slot {slot} has invalid bank {bank}"),
            Self::InvalidFollowingBank {
                slot,
                bank,
                following_bank,
            } => write!(
                f,
                "slot {slot} successor bank {following_bank} is the zero seed, a slot's bank (own bank {bank}), or another slot's successor"
            ),
            Self::InvalidRecurrentVersion {
                slot,
                previous_tape,
                stop,
            } => write!(
                f,
                "slot {slot} reads tape rows {previous_tape} or publishes after {stop} rows outside the slot"
            ),
            Self::InvalidToken { row, token } => write!(f, "row {row} has invalid token {token}"),
            Self::InvalidCoordinates { row, coordinates } => {
                write!(f, "row {row} has invalid coordinates {coordinates:?}")
            }
            Self::InvalidDestination { row, destination } => {
                write!(f, "row {row} has invalid destination {destination}")
            }
            Self::HistoryDomains {
                row,
                expected,
                actual,
            } => write!(
                f,
                "row {row} has {actual} history domains; the batch has {expected}"
            ),
            Self::InvalidFreshSpan { row, fresh } => {
                write!(f, "row {row} has invalid fresh span [{}, {})", fresh[0], fresh[1])
            }
            Self::InvalidVisibleRange { row, range } => write!(
                f,
                "row {row} has invalid visible range [{}, {})",
                range[0], range[1]
            ),
            Self::OverlappingVisibleRanges { row } => {
                write!(f, "row {row} has overlapping visible ranges")
            }
            Self::SelectMismatch { row } => write!(
                f,
                "row {row} selection controls do not match its SELECT demand"
            ),
            Self::InvalidDrawDomain { row, domain } => {
                write!(f, "row {row} has invalid draw domain {domain}")
            }
            Self::InvalidMaskWidth {
                row,
                expected,
                actual,
            } => write!(f, "row {row} mask has {actual} words; expected {expected}"),
            Self::HistoryTooLong { row, actual } => write!(
                f,
                "row {row} history has {actual} tokens; limit is {HISTORY_WIDTH}"
            ),
            Self::InvalidShaping => f.write_str("invalid shaping parameters"),
            Self::InvalidHeadDemand { row, demand } => write!(
                f,
                "head row {row} has incompatible demand bits {}",
                demand.bits()
            ),
            Self::HeadSteps { slot } => write!(
                f,
                "head slot {slot} has a proposal or chained row count other than the batch's steps"
            ),
            Self::FrontSlot { slot } => write!(
                f,
                "front head slot {slot} is not one committed row then its front rows, each with a selection"
            ),
            Self::FrontContinuation { row } => {
                write!(f, "queued row {row} continues no slot of its front head batch")
            }
            Self::EmptyVocabulary => f.write_str("vocabulary must contain at least one token"),
        }
    }
}

impl std::error::Error for PackError {}

impl From<ClassError> for PackError {
    fn from(value: ClassError) -> Self {
        Self::Class(value)
    }
}

impl PackedRowTables {
    /// Pack scheduler-ordered slots into the fixed row-table contract.
    pub fn pack(
        slots: &[Slot],
        vocabulary_size: usize,
        limits: ClassLimits,
    ) -> Result<Self, PackError> {
        Self::pack_covering(slots, vocabulary_size, limits, 1)
    }

    /// Pack into a launch class covering at least `segments` history ranges
    /// per row: the class a reservation sized from a bound on its rows'
    /// ranges.
    pub fn pack_covering(
        slots: &[Slot],
        vocabulary_size: usize,
        limits: ClassLimits,
        segments: usize,
    ) -> Result<Self, PackError> {
        if vocabulary_size == 0 {
            return Err(PackError::EmptyVocabulary);
        }
        let mask_words = vocabulary_size
            .checked_add(31)
            .ok_or(PackError::IntegerOverflow("vocabulary size"))?
            / 32;
        let actual_rows = slots.iter().try_fold(0usize, |count, slot| {
            count
                .checked_add(slot.rows.len())
                .ok_or(PackError::IntegerOverflow("row count"))
        })?;
        let actual_slots = slots.len();

        let domains = slots
            .first()
            .and_then(|slot| slot.rows.first())
            .map_or(0, |row| row.histories.len());
        let mut index = 0usize;
        let mut max_segments = segments.max(1);
        let mut union = Demand::NONE;
        for (slot_index, slot) in slots.iter().enumerate() {
            if slot.rows.is_empty() {
                return Err(PackError::EmptySlot { slot: slot_index });
            }
            if slot.bank < 0 {
                return Err(PackError::InvalidBank {
                    slot: slot_index,
                    bank: slot.bank,
                });
            }
            if slot.following_bank <= 0
                || slots.iter().any(|other| other.bank == slot.following_bank)
                || slots[..slot_index]
                    .iter()
                    .any(|other| other.following_bank == slot.following_bank)
            {
                return Err(PackError::InvalidFollowingBank {
                    slot: slot_index,
                    bank: slot.bank,
                    following_bank: slot.following_bank,
                });
            }
            // A slot commits a nonempty prefix of its rows before its front
            // rows: a front row runs ahead of a committed row, never alone.
            let accepted = slot.rows.len().saturating_sub(slot.front);
            if slot.previous_tape < 0
                || !usize::try_from(slot.stop).is_ok_and(|stop| (1..=accepted).contains(&stop))
            {
                return Err(PackError::InvalidRecurrentVersion {
                    slot: slot_index,
                    previous_tape: slot.previous_tape,
                    stop: slot.stop,
                });
            }
            for (offset, row) in slot.rows.iter().enumerate() {
                if row.token < 0 || (row.token as usize) >= vocabulary_size {
                    return Err(PackError::InvalidToken {
                        row: index,
                        token: row.token,
                    });
                }
                if row.coordinates.iter().any(|coordinate| *coordinate < 0) {
                    return Err(PackError::InvalidCoordinates {
                        row: index,
                        coordinates: row.coordinates,
                    });
                }
                if row.histories.len() != domains {
                    return Err(PackError::HistoryDomains {
                        row: index,
                        expected: domains,
                        actual: row.histories.len(),
                    });
                }
                for history in &row.histories {
                    if history.destination < -1 {
                        return Err(PackError::InvalidDestination {
                            row: index,
                            destination: history.destination,
                        });
                    }
                    let fresh_end = fresh_end(history, offset)?;
                    let start = usize::try_from(history.fresh_start);
                    let end = usize::try_from(fresh_end);
                    if !matches!(
                        (start, end),
                        (Ok(start), Ok(end)) if start <= offset && offset < end && end <= slot.rows.len()
                    ) {
                        return Err(PackError::InvalidFreshSpan {
                            row: index,
                            fresh: [history.fresh_start, fresh_end],
                        });
                    }
                    validate_visible(index, &history.visible)?;
                    max_segments = max_segments.max(history.visible.len());
                }
                let has_select = row.select.is_some();
                if has_select != row.demand.contains(Demand::SELECT) {
                    return Err(PackError::SelectMismatch { row: index });
                }
                union |= row.demand;
                index += 1;
            }
        }
        let class = LaunchClass::covering(actual_rows, max_segments, union, limits)?;
        let m = class.rows();
        let r = class.segments();
        if actual_slots > limits.slots {
            return Err(PackError::Class(ClassError::SlotsTooLarge {
                slots: actual_slots,
                limit: limits.slots,
            }));
        }
        let padded_slots = crate::slot_class(actual_slots, m.min(limits.slots)).ok_or(
            PackError::Class(ClassError::SlotsTooLarge {
                slots: actual_slots,
                limit: m.min(limits.slots),
            }),
        )?;
        let actual_rows_i32 =
            i32::try_from(actual_rows).map_err(|_| PackError::IntegerOverflow("actual rows"))?;
        let b_i32 =
            i32::try_from(padded_slots).map_err(|_| PackError::IntegerOverflow("class slots"))?;

        let mut packed = Self {
            class,
            actual_rows,
            actual_slots,
            slots: padded_slots,
            mask_words,
            mask_count: 0,
            tokens: vec![0; m],
            coordinates: vec![[0; 4]; m],
            histories: vec![
                HistoryTables {
                    visible: vec![vec![[0; 2]; r]; m],
                    fresh: vec![[0; 2]; m],
                    destinations: vec![-1; m],
                };
                domains
            ],
            row_slots: vec![b_i32; m],
            demand: vec![0; m],
            // Trailing padded slots carry empty [actual_rows, actual_rows]
            // ranges so `covered_end` (`segments[B - 1, 1]`) equals
            // `actual_rows` and `slot_index_of_row` binary search stays
            // monotonic and excludes padded rows.
            segments: vec![[actual_rows_i32, actual_rows_i32]; padded_slots + 1],
            bank: vec![-1; padded_slots + 1],
            previous_tape: vec![0; padded_slots + 1],
            following_bank: vec![-1; padded_slots + 1],
            stop: vec![0; padded_slots + 1],
            front: vec![false; m],
            plane_base: vec![0; padded_slots + 1],
            out_rows: Vec::new(),
            select_rows: Vec::new(),
            draws: Vec::new(),
            mask_rows: Vec::new(),
            masks: Vec::new(),
            shaping: Vec::new(),
            history: Vec::new(),
        };

        let mut row_index = 0;
        for (slot_index, slot) in slots.iter().enumerate() {
            let lo = row_index;
            let hi = lo + slot.rows.len();
            // Empty slots are rejected above (`PackError::EmptySlot`); every
            // real slot has `lo < hi`, reserving `lo == hi` exclusively for
            // trailing padded slots.
            assert!(
                hi > lo,
                "invariant violated: real slot {slot_index} is empty; lo == hi is reserved for padded slots"
            );
            packed.segments[slot_index] =
                [as_i32(lo, "segment start")?, as_i32(hi, "segment end")?];
            packed.bank[slot_index] = slot.bank;
            packed.previous_tape[slot_index] = slot.previous_tape;
            packed.following_bank[slot_index] = slot.following_bank;
            packed.stop[slot_index] = slot.stop;
            for (offset, row) in slot.rows.iter().enumerate() {
                packed.tokens[row_index] = row.token;
                packed.coordinates[row_index] = row.coordinates;
                for (tables, history) in packed.histories.iter_mut().zip(&row.histories) {
                    tables.visible[row_index][..history.visible.len()]
                        .copy_from_slice(&history.visible);
                    // Validated nonnegative and within the slot above.
                    tables.fresh[row_index] = [
                        as_i32(lo + history.fresh_start as usize, "fresh start")?,
                        as_i32(lo + fresh_end(history, offset)? as usize, "fresh end")?,
                    ];
                    tables.destinations[row_index] = history.destination;
                }
                packed.row_slots[row_index] = as_i32(slot_index, "row slot")?;
                packed.demand[row_index] = row.demand.bits();
                packed.front[row_index] = offset + slot.front >= slot.rows.len();

                if row.demand.computes_logits() || row.demand.computes_features() {
                    let out_index = packed.out_rows.len();
                    packed.out_rows.push(as_i32(row_index, "output row")?);
                    if let Some(select) = &row.select {
                        packed.select_rows.push(as_i32(out_index, "select row")?);
                        append_select(&mut packed, row_index, select, vocabulary_size)?;
                    }
                }
                row_index += 1;
            }
        }
        packed.mask_count = packed.masks.len();
        Ok(packed)
    }
}

/// Accept the producer's slab boundaries in logical history order and
/// reject ranges that share a row. Arena placement does not follow logical
/// order, so a later range may lie at a lower address than an earlier one.
/// The offset in its slot after the last fresh row the row at `offset`
/// reads (`RowHistory::bidirectional_end`).
fn fresh_end(history: &RowHistory, offset: usize) -> Result<i32, PackError> {
    match history.bidirectional_end {
        Some(end) => Ok(end),
        None => as_i32(offset + 1, "fresh end"),
    }
}

/// The history row tiles (`SLAB_ROW_TILE` rows; tile `t` is rows
/// `[t * SLAB_ROW_TILE, (t + 1) * SLAB_ROW_TILE)`, the unit a domain's pages
/// are whole multiples of) that hold a row of any of the visible ranges
/// `spans` of one history domain: distinct and ascending, then `-1` up to
/// `count` entries. An implementation that keeps per-launch storage for the
/// history rows it reads holds listed tile `i` at slot `i`, so tiles
/// adjacent in the history are adjacent there. `None` when the ranges touch
/// more than `count` tiles.
pub fn history_tiles(spans: impl IntoIterator<Item = [i32; 2]>, count: usize) -> Option<Vec<i32>> {
    let tile = perchcore_state::SLAB_ROW_TILE as i32;
    let mut tiles = spans
        .into_iter()
        .filter(|range| range[1] > range[0])
        .flat_map(|range| range[0] / tile..=(range[1] - 1) / tile)
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    if tiles.len() > count {
        return None;
    }
    tiles.resize(count, -1);
    Some(tiles)
}

fn validate_visible(row: usize, ranges: &[[i32; 2]]) -> Result<(), PackError> {
    let mut ascending_disjoint = true;
    let mut prev_end = 0i32;
    for (index, &range) in ranges.iter().enumerate() {
        if range[0] < 0 || range[0] >= range[1] {
            return Err(PackError::InvalidVisibleRange { row, range });
        }
        if index > 0 && range[0] < prev_end {
            ascending_disjoint = false;
        }
        prev_end = range[1];
    }
    if ascending_disjoint {
        return Ok(());
    }
    let mut ordered = ranges.to_vec();
    ordered.sort_unstable();
    if ordered.windows(2).any(|pair| pair[1][0] < pair[0][1]) {
        return Err(PackError::OverlappingVisibleRanges { row });
    }
    Ok(())
}

fn append_select(
    packed: &mut PackedRowTables,
    row: usize,
    select: &Select,
    vocabulary_size: usize,
) -> Result<(), PackError> {
    if select.draw.domain > 3 {
        return Err(PackError::InvalidDrawDomain {
            row,
            domain: select.draw.domain,
        });
    }
    let (seed_lo, seed_hi) = split_u64(select.draw.seed);
    let (position_lo, position_hi) = split_u64(select.draw.position);
    packed.draws.push([
        select.draw.kind as u32,
        seed_lo,
        seed_hi,
        position_lo,
        position_hi,
        select.draw.domain,
    ]);
    if let Some(mask) = &select.mask {
        if mask.len() != packed.mask_words {
            return Err(PackError::InvalidMaskWidth {
                row,
                expected: packed.mask_words,
                actual: mask.len(),
            });
        }
        packed
            .mask_rows
            .push(as_i32(packed.masks.len(), "mask row")?);
        packed.masks.push(Arc::clone(mask));
    } else {
        packed.mask_rows.push(-1);
    }
    packed.shaping.push(select.shaping.params()?);
    if select.history.len() > HISTORY_WIDTH {
        return Err(PackError::HistoryTooLong {
            row,
            actual: select.history.len(),
        });
    }
    for &token in &select.history {
        if token < -1 || (token >= 0 && (token as usize) >= vocabulary_size) {
            return Err(PackError::InvalidToken { row, token });
        }
    }
    let mut history = [-1; HISTORY_WIDTH];
    history[..select.history.len()].copy_from_slice(&select.history);
    packed.history.push(history);
    Ok(())
}

fn split_u64(value: u64) -> (u32, u32) {
    (value as u32, (value >> 32) as u32)
}

fn as_i32(value: usize, field: &'static str) -> Result<i32, PackError> {
    i32::try_from(value).map_err(|_| PackError::IntegerOverflow(field))
}
