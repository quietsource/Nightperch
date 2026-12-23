//! A load's chosen configurations read from its tuning trace (contract
//! "Tuning trace"): what `--tuning-select` pins, and what each choice's
//! trace says of its precision.

use perchcore_executor::pinned_tuning::PinnedConfiguration;
use seismic::Configuration;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;

/// A unit as the tuning trace names it.
#[derive(Clone, Debug, Deserialize, serde::Serialize)]
struct UnitId {
    entry: String,
    bindings: String,
    statics: BTreeMap<String, u64>,
}

impl UnitId {
    fn name(&self) -> String {
        let statics = self
            .statics
            .iter()
            .map(|(name, value)| format!("{name}={value}"))
            .collect::<Vec<_>>()
            .join(",");
        format!("{} [{}] {{{statics}}}", self.entry, self.bindings)
    }
}

/// One unit of the selection: its chosen configuration and error ratio.
struct Selected {
    unit: UnitId,
    configuration: Configuration,
    error_ratio: Option<f64>,
}

/// One load's chosen configurations, from the tuning trace (contract
/// "Tuning trace").
pub struct Selection {
    alpha: Option<f64>,
    margin_bits: Option<f64>,
    admission: Option<String>,
    units: Vec<Selected>,
}

impl Selection {
    /// The units of load `number` (1-based) of the trace at `path` matching
    /// `unit` (any part of `entry [bindings] {statics}`), or all of them.
    pub fn select(path: &Path, number: usize, unit: Option<&str>) -> Result<Self, String> {
        let mut selection = Self::read(path, number)?;
        selection
            .units
            .retain(|selected| unit.is_none_or(|pattern| selected.unit.name().contains(pattern)));
        if selection.units.is_empty() {
            return Err("the selection pins no unit".into());
        }
        Ok(selection)
    }

    /// Each unit's chosen configuration, as a pin replays it.
    pub fn pins(&self) -> Vec<PinnedConfiguration> {
        self.units
            .iter()
            .map(|selected| PinnedConfiguration {
                entry: selected.unit.entry.clone(),
                bindings: selected.unit.bindings.clone(),
                statics: selected.unit.statics.clone(),
                params: selected.configuration.params.clone(),
                launch_params: selected
                    .configuration
                    .launches
                    .iter()
                    .enumerate()
                    .flat_map(|(launch, params)| {
                        params
                            .iter()
                            .map(move |(name, value)| ((launch, name.clone()), *value))
                    })
                    .collect(),
            })
            .collect()
    }

    /// What the trace states of the selection's precision: each unit's
    /// largest error in the rounding steps governing its admission, and its
    /// square, a dimensionless contribution relative to resolution noise
    /// (not a predicted KL), bounded per unit by α².
    pub fn summary(&self) -> Value {
        let units = self
            .units
            .iter()
            .map(|selected| {
                json!({
                    "unit": selected.unit,
                    "configuration": selected.configuration,
                    "error_ratio": selected.error_ratio,
                    "contribution": selected.error_ratio.map(|ratio| ratio * ratio),
                })
            })
            .collect::<Vec<_>>();
        json!({
            "alpha": self.alpha,
            "margin_bits": self.margin_bits,
            "admission": self.admission,
            "contribution_units": "squared_error_ratio",
            "bound_per_unit": self.alpha.map(|alpha| alpha * alpha).or(self.margin_bits.map(|_| 1.0)),
            "units": units,
            "predicted_contribution": self
                .units
                .iter()
                .map(|selected| selected.error_ratio.map(|ratio| ratio * ratio))
                .sum::<Option<f64>>(),
        })
    }

    /// Load `number` (1-based) of the trace at `path`, a run directory or
    /// a `tuning.jsonl`.
    fn read(path: &Path, number: usize) -> Result<Self, String> {
        let path = if path.is_dir() {
            path.join(crate::tuning::TRACE)
        } else {
            path.to_path_buf()
        };
        let text = std::fs::read_to_string(&path)
            .map_err(|error| format!("tuning trace {}: {error}", path.display()))?;
        Self::parse(&text, number)
            .map_err(|error| format!("tuning trace {}: {error}", path.display()))
    }

    fn parse(text: &str, number: usize) -> Result<Self, String> {
        #[derive(Deserialize)]
        struct Chosen {
            configuration: Configuration,
        }
        #[derive(Deserialize)]
        #[serde(tag = "event", rename_all = "snake_case")]
        enum Event {
            Began {
                schema: Option<String>,
                alpha: Option<f64>,
                margin_bits: Option<f64>,
                admission: Option<String>,
            },
            Finished {
                unit: UnitId,
                chosen: Chosen,
                chosen_error_ratio: Option<f64>,
            },
            #[serde(other)]
            Other,
        }
        let mut loads: Vec<Self> = Vec::new();
        for (index, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let event: Event = serde_json::from_str(line)
                .map_err(|error| format!("line {}: {error}", index + 1))?;
            match event {
                Event::Began {
                    schema,
                    alpha,
                    margin_bits,
                    admission,
                } => {
                    if schema.as_deref() != Some(TRACE_SCHEMA) {
                        return Err(format!(
                            "line {}: schema {schema:?}, not {TRACE_SCHEMA}",
                            index + 1
                        ));
                    }
                    if alpha.is_some_and(|alpha| !alpha.is_finite() || alpha <= 0.0) {
                        return Err(format!(
                            "line {}: alpha must be finite and positive",
                            index + 1
                        ));
                    }
                    if margin_bits.is_some_and(|bits| !bits.is_finite()) {
                        return Err(format!(
                            "line {}: margin_bits must be finite",
                            index + 1
                        ));
                    }
                    loads.push(Self {
                        alpha,
                        margin_bits,
                        admission,
                        units: Vec::new(),
                    });
                }
                Event::Finished {
                    unit,
                    chosen,
                    chosen_error_ratio,
                } => {
                    if chosen_error_ratio.is_some_and(|ratio| !ratio.is_finite() || ratio < 0.0) {
                        return Err(format!(
                            "line {}: error ratio must be finite and nonnegative",
                            index + 1
                        ));
                    }
                    loads
                        .last_mut()
                        .ok_or_else(|| format!("line {}: a unit precedes its load", index + 1))?
                        .units
                        .push(Selected {
                            unit,
                            configuration: chosen.configuration,
                            error_ratio: chosen_error_ratio,
                        });
                }
                Event::Other => {}
            }
        }
        let count = loads.len();
        number
            .checked_sub(1)
            .filter(|index| *index < count)
            .map(|index| loads.swap_remove(index))
            .ok_or_else(|| format!("no load {number} among {count}"))
    }
}

/// The schema of the traces this reader reads: the producer's own.
const TRACE_SCHEMA: &str = perchcore_executor::TRACE_SCHEMA;
