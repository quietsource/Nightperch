//! How far along a generation really is. Engines only count their sampling steps, so loading and
//! decoding are shown as elapsed time, and estimates come from measured step speed and from how
//! long the same settings took before.
use crate::og::data;
use std::collections::HashMap;
use std::time::Instant;

/// Past timings for one model at one size: seconds in total, and seconds after the last step.
pub type Timing = (f32, f32);

#[derive(Clone, Debug)]
pub struct Tracker {
    started: Instant,
    known: Option<Timing>,
    step: Option<(u32, u32)>,
    /// The first step seen, to time the ones after it (the first is slowed by warm-up).
    first: Option<(u32, Instant)>,
    stepped: Option<Instant>,
    finished_steps: Option<Instant>,
    /// The bar never moves backwards.
    shown: f32,
    /// Something was downloaded or repaired, so this run says nothing about the next.
    unusual: bool,
}

fn clock(secs: f32) -> String {
    let s = secs.max(0.0) as u32;
    format!("{}:{:02}", s / 60, s % 60)
}

fn left(secs: f32) -> String {
    match secs {
        s if s < 2.0 => "almost done".into(),
        s if s < 90.0 => format!("about {:.0}s left", s),
        s => format!("about {:.0} min left", (s / 60.0).ceil()),
    }
}

/// Approaches 1 without reaching it.
fn creep(secs: f32, pace: f32) -> f32 {
    1.0 - (-secs.max(0.0) / pace).exp()
}

impl Tracker {
    pub fn new(known: Option<Timing>, now: Instant) -> Self {
        Self { started: now, known, step: None, first: None, stepped: None, finished_steps: None, shown: 0.0, unusual: false }
    }

    pub fn stage(&mut self, text: &str) {
        let low = text.to_lowercase();
        self.unusual |= ["download", "extract", "install", "repair", "fetch"].iter().any(|w| low.contains(w));
    }

    pub fn step(&mut self, current: u32, total: u32, now: Instant) {
        // a second pass (two-stage video models) starts counting again
        if self.step.is_some_and(|(c, t)| current < c || total != t) {
            self.first = None;
            self.finished_steps = None;
        }
        self.step = Some((current, total));
        self.first.get_or_insert((current, now));
        self.stepped = Some(now);
        if current >= total {
            self.finished_steps = Some(now);
        }
    }

    /// Sampling is over and the result is being decoded or saved.
    pub fn finishing(&self) -> bool {
        self.finished_steps.is_some()
    }

    fn step_secs(&self) -> Option<f32> {
        let ((current, _), (first, at), last) = (self.step?, self.first?, self.stepped?);
        (current > first).then(|| (last - at).as_secs_f32() / (current - first) as f32)
    }

    pub fn fraction(&mut self, now: Instant) -> f32 {
        let elapsed = (now - self.started).as_secs_f32();
        let by_phase = match (self.finished_steps, self.step) {
            (Some(at), _) => 0.9 + 0.08 * creep((now - at).as_secs_f32(), 10.0),
            (None, Some((c, t))) => 0.2 + 0.7 * c as f32 / t.max(1) as f32,
            (None, None) => 0.2 * creep(elapsed, 30.0),
        };
        let value = match self.known {
            Some((total, _)) if total > 1.0 => (elapsed / total).min(0.95),
            _ => by_phase,
        };
        self.shown = self.shown.max(value.min(0.99));
        self.shown
    }

    /// "0:42 · about 20s left"
    pub fn timing(&self, now: Instant) -> String {
        let elapsed = (now - self.started).as_secs_f32();
        let tail = self.known.map_or(0.0, |k| k.1);
        let remaining = match (self.finished_steps, self.step, self.step_secs()) {
            (Some(at), ..) => self.known.map(|_| tail - (now - at).as_secs_f32()),
            (None, Some((c, t)), Some(each)) => {
                let since = self.stepped.map_or(0.0, |s| (now - s).as_secs_f32());
                Some(((t - c) as f32 * each - since).max(0.0) + tail)
            }
            _ => self.known.map(|k| k.0 - elapsed),
        };
        match remaining {
            // an overrun estimate says nothing rather than "almost done" for minutes
            Some(r) if r > -5.0 => format!("{} · {}", clock(elapsed), left(r)),
            _ => clock(elapsed),
        }
    }

    /// What to remember for next time.
    pub fn result(&self, now: Instant) -> Option<Timing> {
        let tail = self.finished_steps.map_or(0.0, |at| (now - at).as_secs_f32());
        (!self.unusual).then(|| ((now - self.started).as_secs_f32(), tail))
    }
}

fn file() -> std::path::PathBuf {
    data::home().join("timings.json")
}

pub fn load() -> HashMap<String, Timing> {
    std::fs::read(file()).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

pub fn save(all: &HashMap<String, Timing>) {
    if let Ok(json) = serde_json::to_vec(all) {
        let _ = std::fs::write(file(), json);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn secs(n: u64) -> std::time::Duration {
        std::time::Duration::from_secs(n)
    }

    #[test]
    fn follows_a_real_run_without_ever_claiming_to_be_done() {
        let t0 = Instant::now();
        let at = |s| t0 + secs(s);
        let mut t = Tracker::new(None, t0);
        assert_eq!(t.timing(at(34)), "0:34", "no estimate before the first step");
        assert!(t.fraction(at(34)) < 0.2);
        t.step(1, 8, at(48));
        assert_eq!(t.timing(at(48)), "0:48", "one step is not a rate");
        t.step(3, 8, at(50));
        assert_eq!(t.timing(at(50)), "0:50 · about 5s left");
        t.step(8, 8, at(55));
        assert!(t.finishing());
        assert_eq!(t.timing(at(58)), "0:58");
        assert!(t.fraction(at(600)) < 1.0);
    }

    #[test]
    fn uses_the_last_run_and_never_goes_backwards() {
        let t0 = Instant::now();
        let mut t = Tracker::new(Some((60.0, 4.0)), t0);
        assert_eq!(t.timing(t0 + secs(10)), "0:10 · about 50s left");
        let early = t.fraction(t0 + secs(30));
        t.step(1, 8, t0 + secs(31));
        assert!(t.fraction(t0 + secs(31)) >= early);
        assert_eq!(t.timing(t0 + secs(200)), "3:20");
    }
}
