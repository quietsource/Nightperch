//! The load's own serving rates: what every memory holding's value is
//! multiplied by (a bank slot's step saving by decode steps a second, a
//! prefix's saved tokens by requests a second and the prefill's seconds a
//! token). Measured from this load's serving alone, never from recorded
//! data of a model.
//!
//! Each count decays exponentially with a time constant the owner chooses
//! (the span the memory decisions are earned over), so the rates follow
//! the workload as it changes. Before the load serves, the counts start at
//! a prior's rates over one time constant: the measurements replace the
//! prior as they accumulate, at the same decay, with no weight of their own
//! to choose.
use perchcore_cost_model::WorkloadRates;
use std::time::{Duration, Instant};

/// The decaying counts the rates are read from.
#[derive(Clone, Debug)]
pub struct WorkloadMeter {
    /// The time constant every count decays with.
    constant: Duration,
    /// When the counts were last decayed.
    at: Instant,
    decode_steps: f64,
    requests: f64,
    vision_uses: f64,
    /// Tokens prefilled and the prefill seconds they took, decayed alike;
    /// the speed is the prior's until a prefill is measured.
    prefill_tokens: f64,
    prefill_seconds: f64,
    prior_prefill_speed: f64,
}

impl WorkloadMeter {
    /// A meter at `now` whose counts decay with `constant`, starting from
    /// `prior` over one constant.
    ///
    /// # Panics
    /// Where `constant` is zero: a rate needs a span.
    pub fn new(prior: WorkloadRates, constant: Duration, now: Instant) -> Self {
        assert!(!constant.is_zero(), "a workload meter decays over a span, not zero");
        let span = constant.as_secs_f64();
        Self {
            constant,
            at: now,
            decode_steps: prior.decode_steps_per_s * span,
            requests: prior.requests_per_s * span,
            vision_uses: prior.vision_uses_per_s * span,
            prefill_tokens: 0.0,
            prefill_seconds: 0.0,
            prior_prefill_speed: prior.prefill_tokens_per_s,
        }
    }

    /// Decay every count to `now`; a reading earlier than the last is the
    /// same instant.
    fn decay(&mut self, now: Instant) {
        let elapsed = now.saturating_duration_since(self.at).as_secs_f64();
        let kept = (-elapsed / self.constant.as_secs_f64()).exp();
        for count in [
            &mut self.decode_steps,
            &mut self.requests,
            &mut self.vision_uses,
            &mut self.prefill_tokens,
            &mut self.prefill_seconds,
        ] {
            *count *= kept;
        }
        self.at = self.at.max(now);
    }

    /// `steps` decode steps ended at `now`.
    pub fn decoded(&mut self, now: Instant, steps: u64) {
        self.decay(now);
        self.decode_steps += steps as f64;
    }

    /// A prefill round of `tokens` tokens ended at `now`, after `seconds`:
    /// what the prefill's speed is read from.
    pub fn prefilled(&mut self, now: Instant, tokens: u64, seconds: f64) {
        self.decay(now);
        self.prefill_tokens += tokens as f64;
        self.prefill_seconds += seconds.max(0.0);
    }

    /// A request arrived at `now`, its input encoded by the vision
    /// projector where `vision`.
    pub fn requested(&mut self, now: Instant, vision: bool) {
        self.decay(now);
        self.requests += 1.0;
        self.vision_uses += f64::from(u8::from(vision));
    }

    /// The rates at `now`: each decayed count over the time constant.
    pub fn rates(&self, now: Instant) -> WorkloadRates {
        let mut meter = self.clone();
        meter.decay(now);
        let span = self.constant.as_secs_f64();
        WorkloadRates {
            decode_steps_per_s: meter.decode_steps / span,
            prefill_tokens_per_s: if meter.prefill_seconds > 0.0 {
                meter.prefill_tokens / meter.prefill_seconds
            } else {
                meter.prior_prefill_speed
            },
            requests_per_s: meter.requests / span,
            vision_uses_per_s: meter.vision_uses / span,
        }
    }
}
