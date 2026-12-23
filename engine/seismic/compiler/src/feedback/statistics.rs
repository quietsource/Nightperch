//! Finite-stage error spending for adaptive, fixed-case median comparisons.

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Interval {
    pub lower: f64,
    pub upper: f64,
}

pub(super) fn alpha(delta: f64, event: u64, stage: u32) -> f64 {
    let event = event as f64;
    delta / (2.0 * event * (event + 1.0) * 2.0_f64.powf(stage as f64 + 1.0))
}

pub(super) fn median(samples: &[f64]) -> f64 {
    let mut values = samples.to_vec();
    values.sort_by(f64::total_cmp);
    let n = values.len();
    if n == 0 {
        return f64::INFINITY;
    }
    if n % 2 == 0 {
        values[n / 2 - 1] / 2.0 + values[n / 2] / 2.0
    } else {
        values[n / 2]
    }
}

/// Order-statistic interval, with an uninformative bound when even the extreme
/// order statistics cannot meet the allocated error. Logs avoid underflow.
pub(super) fn median_interval(samples: &[f64], alpha: f64) -> Interval {
    let unknown = Interval {
        lower: 0.0,
        upper: f64::INFINITY,
    };
    if samples.is_empty()
        || !(0.0..1.0).contains(&alpha)
        || samples.iter().any(|v| !v.is_finite() || *v < 0.0)
    {
        return unknown;
    }
    let n = samples.len();
    let mut log_probability = -(n as f64) * std::f64::consts::LN_2;
    let mut log_tail = f64::NEG_INFINITY;
    let mut index = None;
    for k in 0..=(n - 1) / 2 {
        let max = log_tail.max(log_probability);
        log_tail = max + ((log_tail - max).exp() + (log_probability - max).exp()).ln();
        if std::f64::consts::LN_2 + log_tail <= alpha.ln() {
            index = Some(k);
        } else {
            break;
        }
        log_probability += ((n - k) as f64).ln() - ((k + 1) as f64).ln();
    }
    let Some(index) = index else {
        return unknown;
    };
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    Interval {
        lower: sorted[index],
        upper: sorted[n - index - 1],
    }
}
