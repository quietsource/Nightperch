//! Whether a load's expert bank is at rest across a timed span: the one
//! owner of what a steady prefill sample or decode step is, which every
//! cell's timing takes ([`BankRest`]).

use crate::engine::Engine;
use perchcore_executor::ExpertTargets;
use serde_json::{json, Value};

/// The most spans a cell runs while the bank sits unmoved and not at rest
/// ([`Progress`]): at them the bank is taken never to rest, and the cell is
/// refused with what moved.
pub const STEADY_ATTEMPTS: usize = 4;

/// What moved across a span that did not run steady: the bank before and
/// after it ([`BankRest::moved`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Moved {
    before: BankRest,
    after: BankRest,
}

impl Moved {
    /// What moved, as the cell reports it.
    pub fn record(&self) -> Value {
        let Self { before, after } = self;
        json!({
            "resizes_begun": after.resizes.begun - before.resizes.begun,
            "resizing": [before.resizes.running, after.resizes.running],
            "resize_advances": after.resizes.advances - before.resizes.advances,
            "slots": [before.slots, after.slots],
            "host_slots": [before.host, after.host],
            "cover_begun": after.cover.begun - before.cover.begun,
            "covering": [before.cover.reading, after.cover.reading],
        })
    }
}

/// Whether a bank that is not at rest is on its way there: the one bound on
/// how long a cell waits for it. A bank's slots and its host tier's grow
/// (or shrink) toward their targets (`ExpertTargets`) until they rest, as
/// a resize advances at flight boundaries and changes them as it installs
/// or joins them, so the wait has no span count; it ends where the moves
/// stop making progress, which is a defect of the bank, not a slow
/// measurement: a slot count that turns back on an earlier move's
/// direction while the targets stand where they stood at that move (a
/// resize reversing the one before it toward the same targets), or a bank
/// that sits unmoved and not at rest for `STEADY_ATTEMPTS` spans since its
/// slots last moved. Targets that move (memory freed or taken, or the
/// decode priced, which shrinks an unpriced bank grown to its ceiling
/// back to where its misses stop falling) forget the directions taken
/// toward the old ones. A direction is taken only from a move toward the
/// targets: a resize installs at a flight boundary several spans after it
/// begins, so one begun toward the old targets may land away from the new
/// ones, and the move back toward them is no reversal. A span moves the
/// bank where its slots or its host tier's change across it; one a running
/// resize is advanced across (`ExpertResizes::advanced_to`) is on its way,
/// neither moved nor unmoved; any other is unmoved, whatever resizes or
/// cover reads began and ended within it, so a bank that begins resizes or
/// reads that change no slots is refused.
#[derive(Default)]
pub struct Progress {
    unmoved: usize,
    /// The targets at the last span taken, which the directions were taken
    /// toward.
    targets: Option<ExpertTargets>,
    slots: Option<std::cmp::Ordering>,
    host: Option<std::cmp::Ordering>,
}

impl Progress {
    /// Take a span's `moved` and the bank's targets at its end
    /// ([`BankRest::targets`]); why the bank is making no progress, if it
    /// is not.
    pub fn note(&mut self, moved: &Moved, targets: Option<ExpertTargets>) -> Result<(), String> {
        use std::cmp::Ordering::{Equal, Greater};
        let Moved { before, after } = moved;
        if self.targets != targets {
            (self.targets, self.slots, self.host) = (targets, None, None);
        }
        let mut resized = false;
        let slots = targets.map(|targets| (targets.slots.cmp(&before.slots), targets.slots.cmp(&after.slots)));
        let host = targets.map(|targets| (targets.host.cmp(&before.host), targets.host.cmp(&after.host)));
        for (name, direction, now, toward) in [
            ("slots", &mut self.slots, after.slots.cmp(&before.slots), slots),
            ("host tier slots", &mut self.host, after.host.cmp(&before.host), host),
        ] {
            if now == Equal {
                continue;
            }
            resized = true;
            let word = |direction| if direction == Greater { "grew" } else { "shrank" };
            if let Some(earlier) = direction.filter(|earlier| *earlier != now) {
                return Err(format!(
                    "the bank's {name} {} after they {}, its targets unchanged ({targets:?}): \
                     its resizes do not converge",
                    word(now),
                    word(earlier)
                ));
            }
            // A move that stops at the target or short of it is toward it; one
            // that overshoots (a stale install landing past targets that have
            // since dropped) sets nothing.
            if toward.is_some_and(|(from_before, from_after)| from_before == now && from_after != now.reverse()) {
                *direction = Some(now);
            }
        }
        match (resized, before.resizes.advanced_to(after.resizes)) {
            (true, _) => self.unmoved = 0,
            (false, true) => {}
            (false, false) => self.unmoved += 1,
        }
        match self.unmoved >= STEADY_ATTEMPTS {
            true => {
                Err(format!("the bank sat unmoved and not at rest for {STEADY_ATTEMPTS} spans since its slots moved"))
            }
            false => Ok(()),
        }
    }
}

/// What a timed span's regime follows: the expert bank's resizes begun and
/// whether one runs, its slots, its host tier's slots, and its cover's
/// reads begun and whether they run (`perchcore_executor::ExpertCover`: a
/// tier with a record for every expert read in behind the steps). A span
/// runs steady when none of these moved across it and no resize or cover
/// read ran at either end: its misses are served by a store of the
/// capacity it will keep, and no cover's reads share the drive with its
/// own. Which experts it holds churns at that capacity, each miss landing
/// by use and displacing another once the store is full, which is the
/// steady state itself. A load without a bank is always at rest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BankRest {
    resizes: perchcore_executor::ExpertResizes,
    slots: u64,
    host: Option<u64>,
    cover: perchcore_executor::ExpertCover,
}

impl BankRest {
    /// Its host tier's slots; none without a tier.
    pub fn host_slots(&self) -> Option<u64> {
        self.host
    }

    /// The bank as `engine` holds it now; none without a bank.
    pub fn of(engine: &Engine) -> Result<Option<Self>, String> {
        let residency = engine.domain.expert_residency().map_err(|error| format!("the expert residency: {error}"))?;
        Ok(residency.map(|residency| Self {
            resizes: engine.domain.expert_resizes(),
            slots: residency.slots,
            host: residency.host.map(|host| host.slots),
            cover: residency.cover,
        }))
    }

    /// The targets `engine`'s bank follows now ([`Progress`]); none without
    /// a bank. Read apart from the bank, only where a span did not run
    /// steady: they are derived afresh from the decode's price and the
    /// ledgers, which nothing between timed steps reads.
    pub fn targets(engine: &Engine) -> Result<Option<ExpertTargets>, String> {
        engine.domain.expert_targets().map_err(|error| format!("the expert bank's targets: {error}"))
    }

    /// The bank as `engine` holds it once its cover reads nothing, waited
    /// for: a span begins only there. The cover reads on the bank's own
    /// threads, for minutes where it reads much, so no span need run to
    /// drive it; the wait is woken by its publication
    /// (`ExecutorDomain::wait_expert_cover`) and bounded only by the run's
    /// own.
    pub fn covered(engine: &Engine) -> Result<Option<Self>, String> {
        engine.domain.wait_expert_cover().map_err(|error| format!("the expert store's cover: {error}"))?;
        Self::of(engine)
    }

    /// Whether a span may begin or end at this bank: no resize runs and no
    /// cover read.
    fn settled(self) -> bool {
        !self.resizes.running && !self.cover.reading
    }

    /// What moved between `before`, read before a span, and `after`; none
    /// where the span ran steady.
    pub fn moved(before: Option<Self>, after: Option<Self>) -> Option<Moved> {
        let (before, after) = before.zip(after)?;
        (before != after || !before.settled()).then_some(Moved { before, after })
    }
}

/// The rows past its history a timed decode of `warm` warm steps, windows
/// of `steps` and `attribution` attributed steps after its window advances
/// at most, its discarded attempts too ([`steady_window`]): what its load's
/// context holds beyond the history. Includes the leading attribution drain
/// step (when `attribution > 0`) and one lookahead successor past the last
/// step so lookahead attribution never hits the context ceiling on its final
/// step.
pub fn decode_context_rows(warm: usize, steps: usize, attribution: usize) -> usize {
    warm + steps + attribution + 1 + usize::from(attribution > 0)
}

/// A decode's one window the bank rests across, the decode never deeper
/// than its histories by more than `warm` steps and its window: each
/// attempt warms the decode to rest, then runs its window (`window`: what
/// it gives, or what the bank moved across it, discarding it), and a
/// discarded attempt's decode begins again from its histories (`rewind`),
/// so the next runs at the depth the first did, as the bank stands.
///
/// The warm-up is `warm` steps (`step` one step, saying what moved across
/// it: [`BankRest::moved`], and `targets` the bank's targets after a step
/// it moved across: [`BankRest::targets`]), then more until one runs at
/// rest, so no window begins inside a resize; each `warm` steps it begins
/// again from the histories. A warm-up past `warm` steps is run again from
/// them, `warm` steps whose last ran at rest, so the window follows a
/// warm-up as the first ran. A warm-up whose bank stops making progress
/// ([`Progress`]), or `STEADY_ATTEMPTS` discarded windows, take the bank
/// never to rest.
/// Gives the window and the discarded attempts' records, in order.
pub fn steady_window<S, W>(
    decode: &mut S,
    warm: usize,
    mut step: impl FnMut(&mut S) -> Result<Option<Moved>, String>,
    mut targets: impl FnMut(&mut S) -> Result<Option<ExpertTargets>, String>,
    mut window: impl FnMut(&mut S) -> Result<Result<W, Value>, String>,
    mut rewind: impl FnMut(&mut S) -> Result<(), String>,
) -> Result<(W, Vec<Value>), String> {
    let mut discarded = Vec::new();
    loop {
        let mut moved = None;
        let mut warmed = 0;
        let mut progress = Progress::default();
        while warmed < warm || moved.is_some() {
            if let Some(moved) = moved.as_ref() {
                if let Err(why) = progress.note(moved, targets(decode)?) {
                    let record = moved.record();
                    let steps = format!("{warmed} warm decode steps");
                    return Err(format!("the expert bank was not at rest after {steps}: {why}: {record}"));
                }
            }
            if warmed > 0 && warmed % warm == 0 {
                rewind(decode)?;
            }
            moved = step(decode)?;
            warmed += 1;
        }
        if warmed > warm {
            rewind(decode)?;
            for _ in 0..warm {
                moved = step(decode)?;
            }
        }
        let outcome = match moved {
            Some(moved) => Err(json!({ "warm": moved.record() })),
            None => window(decode)?,
        };
        match outcome {
            Ok(window) => return Ok((window, discarded)),
            Err(moved) => discarded.push(moved),
        }
        if discarded.len() == STEADY_ATTEMPTS {
            return Err(format!(
                "no decode window ran with the expert bank at rest in {STEADY_ATTEMPTS} attempts: {}",
                Value::from(discarded)
            ));
        }
        rewind(decode)?;
    }
}
