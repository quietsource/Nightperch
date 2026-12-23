use crate::Demand;
use std::fmt;

pub const MAX_CLASS_ROWS: usize = 4096;

/// Row classes at and below this bound are powers of two (decode, verify and
/// concurrency rows); above it up to [`PREFILL_QUANTUM_LIMIT`] they are
/// multiples of [`PREFILL_ROW_QUANTUM`].
pub const SMALL_CLASS_ROWS: usize = 32;
/// Prefill row classes up to [`PREFILL_QUANTUM_LIMIT`] are multiples of this
/// quantum; above it up to [`MAX_CLASS_ROWS`] they step by powers of two.
pub const PREFILL_ROW_QUANTUM: usize = 64;
/// Upper bound of the [`PREFILL_ROW_QUANTUM`] ladder. Above this bound, row
/// classes step by powers of two (`2048`, `4096`).
pub const PREFILL_QUANTUM_LIMIT: usize = 1024;

/// Hardware- and budget-derived row class ladder parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowClassConfig {
    pub max_rows: usize,
    pub small_rows: usize,
    pub prefill_quantum: usize,
}

impl RowClassConfig {
    pub const DEFAULT: Self = Self {
        max_rows: MAX_CLASS_ROWS,
        small_rows: SMALL_CLASS_ROWS,
        prefill_quantum: PREFILL_ROW_QUANTUM,
    };

    /// Derive row-class sizing from the device's roofline prefill knee
    /// (`roofline_knee_rows`) and activation scratch budget
    /// (`scratch_budget_bytes / bytes_per_row`).
    pub fn from_hardware(
        roofline_knee_rows: usize,
        scratch_budget_bytes: u64,
        bytes_per_row: u64,
    ) -> Self {
        let prefill_quantum = roofline_knee_rows.max(2).next_power_of_two();
        let small_rows = (prefill_quantum / 2).max(1);
        let budget_rows = if bytes_per_row > 0 {
            (scratch_budget_bytes / bytes_per_row) as usize
        } else {
            prefill_quantum
        };
        let max_rows = ((budget_rows / prefill_quantum) * prefill_quantum).max(prefill_quantum);
        Self {
            max_rows,
            small_rows,
            prefill_quantum,
        }
    }
}

/// The row class covering `actual` rows under `cfg`.
pub const fn row_class_with(actual: usize, cfg: RowClassConfig) -> Option<usize> {
    if actual == 0 || actual > cfg.max_rows {
        return None;
    }
    if actual <= cfg.small_rows {
        return Some(actual.next_power_of_two());
    }
    Some(actual.div_ceil(cfg.prefill_quantum) * cfg.prefill_quantum)
}

/// Every row class up to `limit` under `cfg`, in ascending order.
pub fn row_classes_with(limit: usize, cfg: RowClassConfig) -> Vec<usize> {
    let Some(last) = row_class_with(limit, cfg) else {
        return Vec::new();
    };
    let mut classes = Vec::new();
    let mut rows = 1;
    while rows <= last {
        classes.push(rows);
        rows = if rows < cfg.small_rows {
            rows * 2
        } else if rows == cfg.small_rows {
            cfg.prefill_quantum
        } else {
            rows + cfg.prefill_quantum
        };
    }
    classes
}

/// The power-of-two class covering `actual` (used for history segments and
/// request slots): `None` for zero or overflow.
pub const fn power_of_two_class(actual: usize) -> Option<usize> {
    if actual == 0 {
        return None;
    }
    actual.checked_next_power_of_two()
}

/// Every power-of-two class up to and including `limit`, in ascending order.
/// Empty when `limit` is zero.
pub fn power_of_two_classes(limit: usize) -> Vec<usize> {
    std::iter::successors(Some(1usize).filter(|&v| v <= limit), move |&v| {
        v.checked_mul(2).filter(|&next| next <= limit)
    })
    .collect()
}

/// The request slot class covering `actual` slots within `limit`: the next
/// power of two, capped at `limit` so padded slots never exceed the runtime's
/// slot limit. `None` for zero slots or slots beyond `limit`.
pub const fn slot_class(actual: usize, limit: usize) -> Option<usize> {
    if actual == 0 || actual > limit {
        return None;
    }
    match actual.checked_next_power_of_two() {
        Some(next) if next <= limit => Some(next),
        _ => Some(limit),
    }
}

/// Every request slot class up to and including `limit`, in ascending order:
/// powers of two up to `limit`, plus `limit` itself when `limit` is not a
/// power of two. Empty when `limit` is zero.
pub fn slot_classes(limit: usize) -> Vec<usize> {
    let mut classes = power_of_two_classes(limit);
    if limit > 0 && classes.last().copied() != Some(limit) {
        classes.push(limit);
    }
    classes
}

/// The row class covering `actual` rows: the next power of two up to
/// [`SMALL_CLASS_ROWS`], the next multiple of [`PREFILL_ROW_QUANTUM`] up to
/// [`PREFILL_QUANTUM_LIMIT`], and the next power of two above it (`2048`,
/// `4096`). `None` for zero rows or rows beyond [`MAX_CLASS_ROWS`].
pub const fn row_class(actual: usize) -> Option<usize> {
    if actual == 0 || actual > MAX_CLASS_ROWS {
        return None;
    }
    if actual <= SMALL_CLASS_ROWS {
        return Some(actual.next_power_of_two());
    }
    if actual <= PREFILL_QUANTUM_LIMIT {
        return Some(actual.div_ceil(PREFILL_ROW_QUANTUM) * PREFILL_ROW_QUANTUM);
    }
    actual.checked_next_power_of_two()
}

/// Every row class a runtime admitting at most `limit` rows can launch, in
/// ascending order: the ladder up to and including the class covering
/// `limit`. Empty when `limit` is zero or exceeds [`MAX_CLASS_ROWS`].
pub fn row_classes(limit: usize) -> Vec<usize> {
    let Some(last) = row_class(limit) else {
        return Vec::new();
    };
    let mut classes = Vec::new();
    let mut rows = 1;
    while rows <= last {
        classes.push(rows);
        rows = if rows < SMALL_CLASS_ROWS {
            rows * 2
        } else if rows == SMALL_CLASS_ROWS {
            PREFILL_ROW_QUANTUM
        } else if rows < PREFILL_QUANTUM_LIMIT {
            rows + PREFILL_ROW_QUANTUM
        } else {
            rows * 2
        };
    }
    classes
}

/// The launches a runtime prepared graphs for: at most `rows` rows, at most
/// `segments` history spans per row (the state store's span limit), and at
/// most `slots` request slots. No [`LaunchClass`] or slot table beyond these
/// bounds is constructed, so every launch names a sealed graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClassLimits {
    pub rows: usize,
    pub segments: usize,
    pub slots: usize,
}

/// Physical preparation class shared by native and planned execution paths.
///
/// The native path uses this as launch shape and qualification data; planned
/// execution additionally uses it as a specialization/cache dimension.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LaunchClass {
    rows: usize,
    segments: usize,
    demand: Demand,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClassError {
    EmptyRows,
    RowsTooLarge { rows: usize, limit: usize },
    SegmentsTooLarge { segments: usize, limit: usize },
    SlotsTooLarge { slots: usize, limit: usize },
}

impl fmt::Display for ClassError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyRows => f.write_str("launch class requires at least one row"),
            Self::RowsTooLarge { rows, limit } => {
                write!(
                    f,
                    "launch class requires {rows} rows but the limit is {limit}"
                )
            }
            Self::SegmentsTooLarge { segments, limit } => write!(
                f,
                "launch class requires {segments} history segments but the limit is {limit}"
            ),
            Self::SlotsTooLarge { slots, limit } => write!(
                f,
                "launch class requires {slots} request slots but the limit is {limit}"
            ),
        }
    }
}

impl std::error::Error for ClassError {}

impl LaunchClass {
    /// Round actual launch requirements within `limits` onto the fixed
    /// ladders: rows onto [`row_class`], segments onto powers of two.
    pub fn covering(
        actual_rows: usize,
        actual_segments: usize,
        demand: Demand,
        limits: ClassLimits,
    ) -> Result<Self, ClassError> {
        if actual_rows == 0 {
            return Err(ClassError::EmptyRows);
        }
        let limit = limits.rows.min(MAX_CLASS_ROWS);
        let rows = row_class(actual_rows)
            .filter(|_| actual_rows <= limit)
            .ok_or(ClassError::RowsTooLarge {
                rows: actual_rows,
                limit,
            })?;
        let actual_segments = actual_segments.max(1);
        if actual_segments > limits.segments {
            return Err(ClassError::SegmentsTooLarge {
                segments: actual_segments,
                limit: limits.segments,
            });
        }
        let segments = power_of_two_class(actual_segments).ok_or(ClassError::SegmentsTooLarge {
            segments: actual_segments,
            limit: limits.segments,
        })?;
        Ok(Self {
            rows,
            segments,
            demand,
        })
    }

    pub const fn rows(self) -> usize {
        self.rows
    }

    pub const fn segments(self) -> usize {
        self.segments
    }

    pub const fn demand(self) -> Demand {
        self.demand
    }
}

impl fmt::Display for LaunchClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "m{}-r{}-d{:x}",
            self.rows,
            self.segments,
            self.demand.bits()
        )
    }
}
