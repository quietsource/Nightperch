//! Vocab-sharded readout and exact online-softmax / top-k reduction on rank 0.
//!
//! Each rank computes a compact [`LocalLogitSummary`] (< 1 KB: `max_logit`,
//! `sum_exp`, and local top-k candidates) over its local shard and sends only
//! that summary to rank 0, which combines all ranks via exact online softmax
//! to match unsharded logits, greedy argmax, and top-k/top-p sampling.

use std::cmp::Ordering;

use crate::mesh::plan::VocabShard;

/// One candidate `(global_token_id, logit)` in a compact per-rank summary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogitCandidate {
    pub token_id: u32,
    pub logit: f32,
}

/// Canonical descending order for [`LogitCandidate`] matching GPU
/// `seismic_argmax_f32` tie-breaking and non-finite semantics:
///
/// - Any non-NaN value beats `NaN`.
/// - Larger IEEE `f32` value wins (`a.logit > b.logit`).
/// - Equal values — including `-0.0 == +0.0` — break ties by lower `token_id`.
///
/// Unlike `f32::total_cmp` (which orders `+0.0 > -0.0`), this treats `-0.0` and
/// `+0.0` as equal so full-logit readout and greedy-only reduction agree on
/// signed-zero ties.
pub fn cmp_logit_candidate(a: &LogitCandidate, b: &LogitCandidate) -> Ordering {
    match (a.logit.is_nan(), b.logit.is_nan()) {
        (true, true) => a.token_id.cmp(&b.token_id),
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => {
            if a.logit > b.logit {
                Ordering::Less
            } else if a.logit < b.logit {
                Ordering::Greater
            } else {
                a.token_id.cmp(&b.token_id)
            }
        }
    }
}

/// Returns `true` iff `(cand_val, cand_idx)` strictly beats `(best_val, best_idx)`
/// under [`cmp_logit_candidate`]: non-NaN beats NaN, `cand_val > best_val` wins,
/// and ties (including `-0.0 == +0.0`) keep the lower token index.
#[inline]
pub fn better_logit(cand_val: f32, cand_idx: u32, best_val: f32, best_idx: u32) -> bool {
    cmp_logit_candidate(
        &LogitCandidate {
            token_id: cand_idx,
            logit: cand_val,
        },
        &LogitCandidate {
            token_id: best_idx,
            logit: best_val,
        },
    ) == Ordering::Less
}

/// Compact per-rank logit summary (< 1 KB for typical `top_k <= 64`) sent to
/// rank 0 for exact global reduction.
#[derive(Clone, Debug, PartialEq)]
pub struct LocalLogitSummary {
    pub rank: usize,
    pub v_start: u64,
    pub v_end: u64,
    /// Maximum masked logit on this rank (`-inf` if all tokens masked).
    pub max_logit: f32,
    /// `sum_{v in shard} exp((logit[v] - max_logit) / temperature)` (`0.0` if
    /// all tokens masked).
    pub sum_exp: f64,
    /// Local top-k candidates sorted descending by `logit` (tie-break by
    /// ascending `token_id`).
    pub top_k: Vec<LogitCandidate>,
}

impl LocalLogitSummary {
    /// Summarize one rank's local masked logits for `temperature > 0` and
    /// `top_k` candidates.
    pub fn from_local_logits(
        rank: usize,
        shard: &VocabShard,
        local_logits: &[f32],
        temperature: f32,
        top_k: usize,
    ) -> Result<Self, String> {
        let width = (shard.range.end - shard.range.start) as usize;
        if local_logits.len() != width {
            return Err(format!(
                "rank {rank} local logits len {} != shard width {width}",
                local_logits.len()
            ));
        }
        let inv_temp = if temperature > 0.0 {
            1.0 / f64::from(temperature)
        } else {
            1.0
        };
        let mut max_logit = f32::NEG_INFINITY;
        for (i, &l) in local_logits.iter().enumerate() {
            if l.is_nan() || l == f32::INFINITY {
                return Err(format!("rank {rank} local logit[{i}] is non-finite ({l})"));
            }
            if l > max_logit {
                max_logit = l;
            }
        }
        let sum_exp = if max_logit.is_finite() {
            local_logits.iter().fold(0.0f64, |acc, &l| {
                if l.is_finite() {
                    acc + ((f64::from(l) - f64::from(max_logit)) * inv_temp).exp()
                } else {
                    acc
                }
            })
        } else {
            0.0
        };
        let k = top_k.max(1).min(local_logits.len());
        let candidates: Vec<LogitCandidate> = if k <= 256 {
            let mut top: Vec<LogitCandidate> = Vec::with_capacity(k);
            for (i, &logit) in local_logits.iter().enumerate() {
                if !logit.is_finite() {
                    continue;
                }
                let cand = LogitCandidate {
                    token_id: (shard.range.start + i as u64) as u32,
                    logit,
                };
                if top.len() < k {
                    let pos = top
                        .binary_search_by(|existing| cmp_logit_candidate(existing, &cand))
                        .unwrap_or_else(|pos| pos);
                    top.insert(pos, cand);
                } else if cmp_logit_candidate(&cand, &top[k - 1]) == Ordering::Less {
                    let pos = top
                        .binary_search_by(|existing| cmp_logit_candidate(existing, &cand))
                        .unwrap_or_else(|pos| pos);
                    top.pop();
                    top.insert(pos, cand);
                }
            }
            top
        } else {
            let mut all: Vec<LogitCandidate> = local_logits
                .iter()
                .enumerate()
                .filter(|(_, &l)| l.is_finite())
                .map(|(i, &logit)| LogitCandidate {
                    token_id: (shard.range.start + i as u64) as u32,
                    logit,
                })
                .collect();
            if all.len() > k {
                all.select_nth_unstable_by(k - 1, cmp_logit_candidate);
                all.truncate(k);
            }
            all.sort_by(cmp_logit_candidate);
            all
        };
        Ok(Self {
            rank,
            v_start: shard.range.start,
            v_end: shard.range.end,
            max_logit,
            sum_exp,
            top_k: candidates,
        })
    }

    /// Serialized wire footprint in bytes (confirming < 1 KB for `top_k <= 64`).
    pub fn wire_bytes(&self) -> usize {
        // max_logit (4) + sum_exp (8) + top_k * (token_id: 4 + logit: 4)
        12 + self.top_k.len() * 8
    }
}

/// Exact global reduction across all ranks' [`LocalLogitSummary`] values on
/// rank 0.
#[derive(Clone, Debug, PartialEq)]
pub struct GlobalLogitReduction {
    pub global_max: f32,
    pub global_sum_exp: f64,
    pub top_k: Vec<LogitCandidate>,
}

impl GlobalLogitReduction {
    /// Combine per-rank summaries via exact online softmax:
    /// `global_max = max_r(max_r)`
    /// `global_sum_exp = sum_r(sum_exp_r * exp((max_r - global_max) / temperature))`.
    pub fn reduce(
        summaries: &[LocalLogitSummary],
        temperature: f32,
        top_k: usize,
    ) -> Result<Self, String> {
        if summaries.is_empty() {
            return Err("GlobalLogitReduction requires at least one rank summary".into());
        }
        for s in summaries {
            if s.max_logit.is_nan() || s.max_logit == f32::INFINITY {
                return Err(format!(
                    "rank {} summary max_logit is non-finite ({})",
                    s.rank, s.max_logit
                ));
            }
        }
        let inv_temp = if temperature > 0.0 {
            1.0 / f64::from(temperature)
        } else {
            1.0
        };
        let global_max = summaries
            .iter()
            .map(|s| s.max_logit)
            .fold(f32::NEG_INFINITY, f32::max);
        let global_sum_exp = if global_max.is_finite() {
            summaries.iter().fold(0.0f64, |acc, s| {
                if s.max_logit.is_finite() && s.sum_exp > 0.0 {
                    acc + s.sum_exp
                        * ((f64::from(s.max_logit) - f64::from(global_max)) * inv_temp).exp()
                } else {
                    acc
                }
            })
        } else {
            0.0
        };
        let mut merged: Vec<LogitCandidate> = summaries
            .iter()
            .flat_map(|s| s.top_k.iter().copied())
            .collect();
        merged.sort_by(cmp_logit_candidate);
        merged.truncate(top_k.max(1));
        Ok(Self {
            global_max,
            global_sum_exp,
            top_k: merged,
        })
    }

    /// Exact global greedy argmax token ID (deterministic tie-break by lowest
    /// `token_id`).
    pub fn argmax_token(&self) -> Option<u32> {
        self.top_k.first().map(|c| c.token_id)
    }

    /// Exact global probability of `candidate` under `temperature`.
    pub fn probability_of(&self, candidate: LogitCandidate, temperature: f32) -> f64 {
        if !self.global_max.is_finite() || self.global_sum_exp <= 0.0 {
            return 0.0;
        }
        let inv_temp = if temperature > 0.0 {
            1.0 / f64::from(temperature)
        } else {
            1.0
        };
        ((f64::from(candidate.logit) - f64::from(self.global_max)) * inv_temp).exp()
            / self.global_sum_exp
    }
}
