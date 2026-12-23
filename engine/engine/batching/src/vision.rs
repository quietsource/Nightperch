//! One prepared vision unit and its planned physical patch class.

use crate::{PREFILL_ROW_QUANTUM, SMALL_CLASS_ROWS};
use perchcore_family_contracts::PreparedVisionInput;
use std::fmt;

/// The cell class an image of `cells` merged cells encodes in: the launch row
/// ladder (the next power of two up to [`SMALL_CLASS_ROWS`], otherwise the
/// next multiple of [`PREFILL_ROW_QUANTUM`]) without the launch row bound.
/// `None` for zero cells or if the rounded class would overflow `usize`.
pub const fn image_cell_class(cells: usize) -> Option<usize> {
    if cells == 0 {
        return None;
    }
    if cells <= SMALL_CLASS_ROWS {
        return Some(cells.next_power_of_two());
    }
    cells
        .div_ceil(PREFILL_ROW_QUANTUM)
        .checked_mul(PREFILL_ROW_QUANTUM)
}

/// Every cell class of images of at most `limit` cells, in ascending order:
/// the ladder up to and including the class covering `limit`.
pub fn image_cell_classes(limit: usize) -> Vec<usize> {
    let Some(last) = image_cell_class(limit) else {
        return Vec::new();
    };
    std::iter::successors(Some(1usize), |&cells| {
        cells
            .checked_add(1)
            .and_then(image_cell_class)
            .filter(|&next| next <= last)
    })
    .collect()
}

#[derive(Clone, Debug)]
pub struct ValidatedVisionBatch {
    input: PreparedVisionInput,
    patch_rows: usize,
    class_patch_rows: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionBatchError {
    pub required_rows: usize,
    pub available_rows: usize,
}

impl fmt::Display for VisionBatchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "vision needs {} patch rows but its class has {}",
            self.required_rows, self.available_rows
        )
    }
}

impl std::error::Error for VisionBatchError {}

impl ValidatedVisionBatch {
    /// `PreparedVisionInput` already proves pixel and spatial alignment. This
    /// constructor adds the only remaining device-independent capacity fact.
    pub fn new(
        input: PreparedVisionInput,
        class_patch_rows: usize,
    ) -> Result<Self, VisionBatchError> {
        let patch_rows = input.spatial().rows();
        if patch_rows == 0 || patch_rows > class_patch_rows {
            return Err(VisionBatchError {
                required_rows: patch_rows,
                available_rows: class_patch_rows,
            });
        }
        Ok(Self {
            input,
            patch_rows,
            class_patch_rows,
        })
    }

    pub fn input(&self) -> &PreparedVisionInput {
        &self.input
    }
    pub fn patch_rows(&self) -> usize {
        self.patch_rows
    }
    pub fn class_patch_rows(&self) -> usize {
        self.class_patch_rows
    }
}
