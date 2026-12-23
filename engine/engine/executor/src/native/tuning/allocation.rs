//! One allocator spends a first-load tuning budget on the units' optional
//! work by value.
//!
//! The budget governs what is started, never what is running. Every unit
//! enters holding a legal published choice, and its choice is legal and
//! published after every piece of its work. What a unit's work adds to its
//! record besides its choice, its measurements, is published once, when
//! the allocator stops: a unit whose record changed since it was published
//! owes that publication ([`Unit::owed`]), priced like any work, and a
//! piece is started only when its whole price and everything owed once it
//! has run fit what remains of the budget ([`seismic::Quote::fits`]). The
//! allocator stops when no unit has such work left and settles what is
//! owed ([`Unit::settle`]) inside the budget. The budget is used in full,
//! to the smallest piece that still fits: a unit runs out of work only
//! when its domain is exhausted.
//! A piece runs to its end or to its cutoff: the instant past which what
//! is owed after it would no longer fit the budget ([`Unit::perform`]). A
//! forecast that was wrong leaves less for what follows; time past the
//! budget is reported with the work that ran into it, its forecast and
//! what it took, and fails nothing.
//!
//! # The ending is work
//!
//! What ends the optional work is owed like any piece of it, and every
//! start holds it back ([`Ending`]). Nothing of it starts unadmitted:
//!
//! - A unit that will be given no more work has its final choice, and what
//!   it owes is settled then, not at the stop: a publication that has run
//!   needs no forecast, and only the units still working at the stop are
//!   held back for by one.
//! - The allocator's own time is of classes it observes as it runs: a pass
//!   that decides what starts, a unit narrowing its piece, a unit giving
//!   up its inputs. A piece is started only if, after it, the pass that
//!   finds nothing more to start and the inputs then given up also fit,
//!   each at its class's price. A class the allocator has not yet run is
//!   held at what bounds it from what the load has observed ([`Own`]): a
//!   pass at the longest operation completed, a narrowing at a pass, and a
//!   unit giving up its inputs at the bytes it frees at the machine's
//!   rate of freeing memory ([`Own::releases`]). Inputs are given up after everything owed is
//!   settled, so a release that outruns its price delays no publication.
//! - Narrowing ([`Unit::narrow`]) is work of the allocator's: a unit's
//!   piece is narrowed only while the narrowing and everything owed still
//!   fit, the piece worth the most first. Units keep their inputs while
//!   pieces are narrowed to what is left.
//!
//! Baseline discovery precedes candidate search: every unit of the
//! objective must contribute actual measurements before their relative
//! service costs are known. Discovery is shared by elapsed effort, with
//! preparation order breaking ties; it never assigns an invented latency to
//! an unknown unit.
//!
//! A discovery piece is admitted at the price it is ranked at
//! ([`Unpriced::admitted`]): what the unit's own earlier points took, and
//! for what that leaves unpriced, what discovery has taken in this load. Its
//! unpriced operations are held to the longest operation the load completed
//! only until discovery has run one. That bound made every pending
//! discovery piece 2 to 3 times one unit's input build: a DeepSeek V4.1
//! load on Metal held 18 demanded units to 22.6 to 33.9 s each after
//! routed_gate_up's 11.29 s build, against the 0.1 to 0.9 s their
//! discovery took, and they left the objective unsearched.
//!
//! A unit that can never start again leaves the work and holds nothing of
//! it back. When nothing can start and nothing is in flight, what remains
//! only shrinks: a unit whose next piece was refused for its bytes, with
//! nothing left that another unit could give up for it, and a unit of the
//! objective still undiscovered then leave ([`Refused`]). An undiscovered
//! unit leaves the objective too: the others' shares are fractions of what
//! was measured, and its unmeasured points are no zero-cost service. Its
//! prerequisites' dependants and the others' search then go on, and the
//! allocator stops only when no unit left has work that starts.
//!
//! Search effort is divided by measured remaining service. A unit's next
//! piece has virtual finish `(effort + price) / (share * opportunity)`:
//! effort is the time already spent on its search, share is its measured
//! fraction of the workload, and opportunity is remaining measured cost
//! (or a measured lead awaiting conversion). The smallest virtual finish
//! runs first. This is an allocation policy, not a prediction that the next
//! candidate wins. Resolved promotions precede further exploration; forms
//! precede refinements within each unit only.
//!
//! Prices come from this load's observed operations ([`Unpriced`]); a
//! candidate's admission still holds what its unit has not observed to the
//! longest operation completed, and reserves what is owed. Compilation
//! effort is charged as well as device work, even when they overlap.
//!
//! A unit composed of other units' choices reads them as they stand when
//! its own work starts; from then they are sealed and receive no more work.
//!
//! # Compiles overlap the device
//!
//! The budget is wall time, and a piece's compile ([`Work::forming`]) needs
//! no device: it runs on a worker ([`Workers`]) while the device measures
//! other work, and its piece measures when its programs are held. The piece
//! is still the unit of admission. It is admitted whole, on its whole
//! price, when its compile starts, and from then it is in flight: its
//! measurement runs when its compile has ended, before anything new is
//! admitted.
//!
//! A compile cannot be interrupted, and one that outruns its price must
//! not take the time held back for the ending, nor run past the budget.
//! A piece that compiles is started only if its compile ends within the
//! budget at the most a compile has taken as far as the load has seen:
//! the longest that has ended. A compile runs only where no stored
//! artifact serves the program: every artifact is the whole program, so
//! every compile a load observes is one that compiled and a load from the
//! store compiles nothing. The ending begins at the
//! cutoff of the pieces in flight, whatever their compiles are doing: the
//! allocator waits for a compile no later than that, and from it nothing
//! more is admitted or measured. A piece whose measurement has not run by
//! then is abandoned ([`Abandoned`]), its unit's choice and record as they
//! were. A compile selects nothing, and every unit holds a legal published
//! choice, so what the units owe is settled while the abandoned compiles
//! still run; they are waited for only once it is, and what they formed is
//! dropped.
//!
//! Three resources are contended, and each is counted as itself.
//!
//! *The device* measures one piece at a time, and takes the admitted
//! pieces in the order they are ready for it: a piece in flight when its
//! own compile is forecast to end ([`Flight::forming_ends`]), a piece that
//! compiles nothing now. The forecast of when the admitted work ends is
//! that queue run forward ([`device_ends`]): the device, free now, takes
//! each piece when it is ready and the pieces ready before it are done. A
//! new piece is admitted when the whole queue with it in its place, and
//! what the units then owe, end within the budget: the one admission rule
//! ([`seismic::Quote::fits`]), which with nothing in flight is that rule
//! unchanged. A compile that is forecast to end long after a new piece
//! would have measured is behind it in the queue and holds nothing of it
//! back; only its own device time must still fit after.
//!
//! *Worker threads* run the compiles, and a compile needs as many as it
//! forms at once ([`Workers::needs`]). There are as many as the host runs
//! in parallel ([`Workers::free`]), and a compile starts only when the
//! threads it needs are free: a compile started on threads it shares runs
//! longer than it was priced. Nothing else limits how many compiles run at
//! once.
//!
//! *Memory*: a piece in flight holds its footprint from the moment its
//! compile starts (below), so compiles overlap only as far as their
//! pieces' bytes fit under the ceiling together.
//!
//! A compile is started so that its piece is ready when the device is done
//! with the pieces ready before it, and no sooner: at the forecast end of
//! that work less the compile's own forecast, or now if that is past.
//! Started later, the device would wait for it. Started earlier, it would
//! commit the device to a piece that the evidence of the pieces ahead of
//! it might outrank, and gain nothing: its piece would wait its turn. With
//! compiles of one second and measurements of a fifth, five compiles are
//! in flight at once, each started a fifth of a second after the last.
//! Until a compile is due the allocator waits, for that moment, for a
//! compile to end or for the ending, whichever is first
//! ([`Workers::wait`]).
//!
//! Time past the budget is at most what work in flight when the budget
//! ended took: a piece performed across the budget's end because its
//! runtime could not stop it sooner, or an abandoned compile that ran past
//! the settling. Nothing is admitted after it.
//!
//! # Bytes are admitted like seconds
//!
//! The load's tuning has a ceiling on what it holds ([`Unit::free`] is what
//! is left under it). A piece is priced in bytes as it is in seconds
//! ([`seismic::Footprint`]): what it adds, at its most, to what is held when
//! it starts. It is started only if that fits what is free, less the bytes
//! of the pieces in flight; a piece that does not fit is not started, and
//! nothing raises the ceiling for it.
//!
//! Where the device has memory of its own, host RAM is a second domain with
//! its own ceiling ([`Unit::host_free`]) and its own price
//! ([`Unit::host_footprint`]). The two do not substitute: a piece starts
//! only if it fits both, and one that the host refuses is made room for as
//! one the device refuses is, by what the load returns and what other units
//! give up.
//!
//! A unit's built inputs are owned by its work. They stay between two of
//! its pieces while both hold: the unit still offers work that fits what
//! remains of the budget, and no piece chosen ahead of it needs the bytes.
//! Keeping them costs nothing while they fit, and building them again
//! costs seconds of the budget, so nothing is given up without need. A
//! unit with no work left that can start gives its inputs up at once: one
//! whose work no longer fits the budget, and one refused for its bytes for
//! the load, whose piece with its own inputs needs more than the optional
//! work may ever hold ([`Unit::capacity`]). A unit refused for bytes that
//! others still hold keeps its inputs while other work may free them, and
//! gives them up when it leaves the work (above). When
//! the chosen piece does not fit, the units not in flight give theirs up
//! one at a time, the one whose own next work is worth least first, until
//! it fits; a unit that gave its inputs up offers its next piece with
//! their rebuilding priced in, so it competes at what it now costs.
//!
//! What giving inputs up returns is one account ([`Unit::returned`]): the
//! bytes of what the givers' inputs bind and no other unit's inputs bind.
//! Units' inputs share what several of them read, such as one weight, and
//! that returns only when the last unit binding it gives it up, the
//! refused piece's own unit among them. Nothing is given up for a piece
//! that would not fit with everything the account says giving up returns,
//! and a unit whose giving up returns nothing while others keep their
//! share waits behind one whose giving up returns some: one DeepSeek load
//! gave up two units' 26.5 GB of expert weights for a piece the unit
//! binding them refused, and the device's charges did not fall.
//!
//! The programs a unit formed are held the same way ([`Unit::programs`]):
//! they stay for as long as they fit, so nothing is compiled twice, and
//! are given up by need alone, never by what they were formed for. When
//! the chosen piece does not fit, a unit gives up its programs before its
//! inputs ([`Unit::give_up`]), the unit whose next work is worth least
//! first, and its next piece is priced with forming what it runs again.
//! Everything a unit still holds leaves with it when the optional work
//! ends.

use seismic::{Quote, Stage, Work};
use std::collections::BTreeMap;
use std::time::Duration;

/// What is free of host RAM where it is a memory domain of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HostRoom {
    /// The host is not a domain apart, or has no ceiling.
    Unbounded,
    /// The bytes left under the host's ceiling.
    Free(u64),
    /// The load's tuning holds more on the host than its ceiling: nothing
    /// starts, whatever it is priced, until what is held for nothing has
    /// been returned or given up. Most of what a compile takes it frees
    /// again, and freed memory counts until it is returned
    /// ([`Unit::reclaim`]), so this is also what returns it in time.
    Exceeded,
}

impl HostRoom {
    /// Whether a piece taken to add `bytes` may start beside pieces in
    /// flight taken to add `flying`, once `returned` host bytes are freed.
    fn admits_with(self, bytes: u64, flying: u64, returned: u64) -> bool {
        match self {
            Self::Unbounded => true,
            Self::Free(free) => bytes <= free.saturating_add(returned).saturating_sub(flying),
            Self::Exceeded => returned > 0,
        }
    }

    /// Whether a piece taken to add `bytes` may start beside pieces in
    /// flight taken to add `flying`.
    fn admits(self, bytes: u64, flying: u64) -> bool {
        self.admits_with(bytes, flying, 0)
    }
}

/// Time since the tuning began.
pub(crate) trait Clock {
    fn now(&self) -> Duration;
}

/// What `host` bytes of host work no piece prices take of the device's room:
/// all of them where the ceiling is `shares`d, nothing where host RAM is a
/// domain apart. The one rule, whoever asks: [`Unit::shared_host`] for a
/// charge, the tuner's compile waves for the room they may fill.
pub(super) fn shared_host(shares: bool, host: u64) -> u64 {
    if shares {
        host
    } else {
        0
    }
}

/// One tuning unit's optional work. The unit holds a legal published choice
/// before, between and after every piece of it.
pub(crate) trait Unit {
    type Context;
    type Failure;
    /// The compile of a piece of work, to run off the device, and what it
    /// formed.
    type Forming;
    type Formed;
    /// Recompute the shared served-work objective from current evidence over
    /// active units (`members`): discovered units contribute measured baseline
    /// times while undiscovered units contribute calibrated estimates. Refresh
    /// performs no device work.
    fn refresh(
        _units: &mut [Self],
        _members: &[bool],
        _context: &mut Self::Context,
    ) -> Result<(), Self::Failure>
    where
        Self: Sized,
    {
        Ok(())
    }
    /// Whether the unit's defaults are measured at every baseline point:
    /// what comparing candidates across the objective needs of it.
    fn discovered(&self) -> bool;

    /// The units whose current choices this unit's work reads.
    fn prerequisites(&self) -> Vec<usize> {
        Vec::new()
    }
    /// The unit's share of expected step time at its defaults: seeded from
    /// physics-based estimates at t=0 and updated as units complete baseline
    /// discovery.
    fn share(&self) -> f64;
    /// The kind of unit: units of one kind check the same untimed points
    /// in their conversions ([`Unpriced`]).
    fn kind(&self) -> &'static str {
        ""
    }
    /// The unit's next piece of work, priced in full; none when it has
    /// none left.
    fn next(&self) -> Option<Work>;
    /// The compile of the unit's next piece of work ([`Work::forming`]);
    /// none when the piece compiles nothing ahead of its measurement.
    fn forming(&self) -> Option<Self::Forming>;
    /// Hold what the next piece's compile formed, which took `took`.
    fn formed(
        &mut self,
        formed: Self::Formed,
        took: Duration,
        context: &mut Self::Context,
    ) -> Result<(), Self::Failure>;
    /// Run the unit's next piece of work to its end, or until `before`, the
    /// piece's cutoff, whichever is first: what the piece has completed by
    /// then is kept, and nothing incomplete becomes evidence. Returns the
    /// longest single operation the unit has completed.
    fn perform(
        &mut self,
        context: &mut Self::Context,
        before: Duration,
    ) -> Result<Duration, Self::Failure>;
    /// The bytes of the inputs the unit holds, built for its work: every
    /// allocation they bind, those other units' inputs bind too among them;
    /// zero when it holds none. What holding them takes of the ceiling,
    /// not what giving them up returns ([`Unit::returned`]).
    fn holding(&self) -> u64 {
        0
    }
    /// What `givers` giving their inputs up together returns: the bytes of
    /// the allocations their inputs bind that no other unit's inputs bind.
    /// What only one unit's inputs bind returns when it gives them up; what
    /// several units' inputs bind, a weight their cases all read, returns
    /// only when every one of them does. The one account the allocator
    /// gives up from.
    fn returned(units: &[Self], givers: &[usize]) -> u64
    where
        Self: Sized,
    {
        givers.iter().map(|giver| units[*giver].holding()).sum()
    }
    /// What building the inputs the unit holds took, priced: what giving
    /// them up is held to before the load has observed inputs given up,
    /// where no rate of freeing memory is known ([`Unit::release_rate`]).
    fn built(&self) -> Quote {
        Quote::default()
    }
    /// Give up the inputs the unit holds. Its next piece builds them again
    /// and is priced with that, in seconds and in bytes.
    fn release(&mut self, _context: &mut Self::Context) {}
    /// The bytes of the formed programs the unit holds for work to come;
    /// zero when it holds none.
    fn programs(&self) -> u64 {
        0
    }
    /// Give up the formed programs the unit holds. Its next piece forms
    /// what it runs again and is priced with that.
    fn give_up(&mut self, _context: &mut Self::Context) {}
    /// The most a single piece of the unit's work has added to the bytes
    /// held beyond the inputs it kept resident: what an unpriced footprint
    /// is held to. Inputs a piece built stay resident and are counted in
    /// what is held from then on, so they are not counted again. A piece
    /// measured to add 0 bytes prices them at 0, like any measure. None
    /// while no piece of the unit has been measured: an unpriced footprint
    /// then has no bound, and its piece runs with no other such piece in
    /// flight.
    fn largest_footprint(&self) -> Option<u64> {
        None
    }
    /// The bytes the load's tuning may still take under its ceiling; none
    /// when no ceiling is known, and nothing is then bounded.
    fn free(_context: &Self::Context) -> Option<u64>
    where
        Self: Sized,
    {
        None
    }
    /// Offer the unit's next piece with one challenger fewer; false when it
    /// has no fewer to offer. Asked when the piece's seconds do not fit
    /// what remains of the budget and nothing else can start: the last
    /// pieces of a load are sized to what is left, so no second of the
    /// budget stays unused while a smaller piece would fit it.
    fn narrow(&mut self, _context: &mut Self::Context) -> bool {
        false
    }
    /// The unit's next piece was refused for its bytes for good
    /// ([`Refusal::Bytes`]): the unit left the work with nothing in flight,
    /// what is held for nothing returned, and nothing another unit could
    /// give up for it, or the ending began with it waiting for room. Told
    /// before what the unit owes is settled, so the record it then
    /// publishes states what stopped its search.
    fn refused_for_bytes(&mut self, _context: &mut Self::Context) {}
    /// Give back what the load holds for nothing: memory it has freed that
    /// still counts against its ceiling. Asked when a chosen piece's bytes
    /// do not fit, before any unit gives its inputs up for it.
    fn reclaim(_context: &mut Self::Context)
    where
        Self: Sized,
    {
    }
    /// What the load holds beside the units' inputs that it builds again
    /// when next needed: the host bytes dropping it returns. Where host RAM
    /// is a domain apart ([`Unit::host_free`]), it relieves that host domain;
    /// otherwise it relieves [`Unit::free`]. Dropped only when what the
    /// units' give-ups return falls short of the room a piece needs and it
    /// makes up the rest, so a load that never needs it never builds it again.
    fn spare(_context: &Self::Context) -> u64
    where
        Self: Sized,
    {
        0
    }
    /// Drop what [`Unit::spare`] counts.
    fn drop_spare(_context: &mut Self::Context)
    where
        Self: Sized,
    {
    }
    /// The host bytes releasing this unit's resident inputs is taken to
    /// return, where host RAM is a domain apart ([`Unit::host_free`]):
    /// zero when the unit holds no inputs or its inputs hold no host RAM.
    fn host_holding(&self, _context: &Self::Context) -> u64 {
        0
    }
    /// What the unit owes when the allocator stops, priced: publishing its
    /// record, when its optional work changed the record since it was last
    /// published. `worked`: what it owes once one more piece of its work
    /// has run.
    fn owed(&self, _worked: bool) -> Quote {
        Quote::default()
    }
    /// Settle what the unit owes ([`Unit::owed`]): the allocator stopped.
    fn settle(&mut self, _context: &mut Self::Context) -> Result<(), Self::Failure> {
        Ok(())
    }
    /// The bytes free under the ceiling when the units' optional work holds
    /// nothing: the most any piece can ever be given. None without a
    /// ceiling.
    fn capacity(_context: &Self::Context) -> Option<u64>
    where
        Self: Sized,
    {
        None
    }
    /// The host bytes the load's tuning may still take, where host RAM is
    /// a memory domain apart from the one [`Unit::free`] counts (a device
    /// whose driver holds its allocations); none where it is not, or
    /// without a ceiling. The two domains do not substitute: a piece is
    /// started only if it fits both.
    fn host_free(_context: &Self::Context) -> HostRoom
    where
        Self: Sized,
    {
        HostRoom::Unbounded
    }
    /// Whether the device's room and host RAM share one ceiling, which
    /// [`Unit::free`] then holds all of: host RAM is no domain apart
    /// ([`Unit::host_free`] is unbounded), a piece's footprint prices
    /// everything it adds under the ceiling, its host bytes among them, and
    /// the host bytes of work no piece prices take of [`Unit::free`]
    /// beside the pieces ([`Unit::shared_host`]).
    fn shares_host(_context: &Self::Context) -> bool
    where
        Self: Sized,
    {
        false
    }
    /// The one rule by which host work outside the pieces shares the
    /// device's room: what `host` bytes added to the process's footprint
    /// by work no piece's footprint prices (compiles, a spare) take of
    /// [`Unit::free`]. Where the ceiling is shared ([`Unit::shares_host`])
    /// all of `host` takes of it; elsewhere host RAM is a domain apart
    /// ([`Unit::host_free`]) and host work takes nothing of the device's
    /// room. A piece's own host bytes are never among `host`: its
    /// footprint already counts them.
    fn shared_host(context: &Self::Context, host: u64) -> u64
    where
        Self: Sized,
    {
        shared_host(Self::shares_host(context), host)
    }
    /// The bytes a second the machine frees memory at, a generic figure of
    /// the machine: what giving inputs up is priced by before the load has
    /// observed a give-up, the bytes it frees at this rate. None where no
    /// rate is known.
    fn release_rate(_context: &Self::Context) -> Option<f64>
    where
        Self: Sized,
    {
        None
    }
    /// What a piece of the unit's work is taken to add to that host domain:
    /// the most one has added. None before a piece of the unit has run:
    /// its price is then not known, and a piece without a price runs with
    /// no other such piece in flight.
    fn host_footprint(&self, _context: &Self::Context) -> Option<u64> {
        Some(0)
    }
    /// The host bytes one thread of a compile holds while it runs, as this
    /// load observed its compiles; nothing where the host is not a domain
    /// apart.
    fn compile_host(_context: &Self::Context) -> u64
    where
        Self: Sized,
    {
        0
    }
}

/// Where units' compiles run while the device does other work.
pub(crate) trait Workers<U: Unit> {
    /// The threads `forming` runs on at once.
    fn needs(&self, forming: &U::Forming) -> usize;
    /// The threads no compile in flight runs on.
    fn free(&self) -> usize;
    /// The host bytes one thread of a compile holds while it runs, as the
    /// compiles run here so far showed; nothing before one has.
    fn compile_host(&self) -> u64 {
        0
    }
    /// Start `unit`'s compile. It runs to its end.
    fn start(&mut self, unit: usize, forming: U::Forming);
    /// The compiles that have ended, without waiting: each unit, what its
    /// compile formed and what it took.
    fn ended(&mut self) -> Vec<(usize, U::Formed, Duration)>;
    /// Wait for the next compile to end, no longer than `within` when one
    /// is given: none when none ended in that time.
    fn wait(&mut self, within: Option<Duration>) -> Option<(usize, U::Formed, Duration)>;
}

/// A piece of work the allocator started, and what it took.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Admitted {
    pub unit: usize,
    pub stage: Stage,
    /// Its price when it was started.
    pub quote: Quote,
    /// When it was started.
    pub began: Duration,
    /// What its compile took on a worker, when it ran ahead.
    pub formed: Option<Duration>,
    /// When its work on the device began and what that took.
    pub performed: Duration,
    pub actual: Duration,
}

/// A piece of work admitted whose compile runs, or has ended and awaits
/// the device.
struct Flight {
    unit: usize,
    work: Work,
    began: Duration,
    /// When its compile is forecast to end.
    forming_ends: Duration,
    /// The forecast of its work on the device.
    device: Duration,
    /// What its compile took, once it ended.
    formed: Option<Duration>,
    /// The host bytes its compile is taken to hold while it runs
    /// ([`Unit::compile_host`], on each of its threads).
    compile_host: u64,
    /// It was admitted with bytes of a price not yet observed: until it
    /// has run, no other such piece starts.
    unpriced: bool,
}

/// A piece of work admitted whose measurement never ran: the allocator's
/// ending began before it could.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Abandoned {
    pub unit: usize,
    pub stage: Stage,
    /// Its price when it was started.
    pub quote: Quote,
    /// When it was started.
    pub began: Duration,
    /// What its compile took on a worker.
    pub formed: Duration,
}

/// What a piece of work that was not started did not fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// Its seconds did not fit what remained of the budget.
    Seconds,
    /// Its bytes did not fit under the ceiling, with every other unit's
    /// inputs given up.
    Bytes,
}

/// A piece of work not started because its price did not fit what remained.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Refused {
    pub unit: usize,
    pub stage: Stage,
    pub quote: Quote,
    pub footprint: seismic::Footprint,
    pub refusal: Refusal,
    /// What its footprint's unpriced operations were each held to
    /// ([`Unit::largest_footprint`]).
    pub largest: Option<u64>,
    /// What the room was when its bytes last found nothing to give up for
    /// them; none when they never did.
    pub starved: Option<Starved>,
}

/// A piece whose bytes did not fit with everything other units could give
/// up for it: what was free, and what giving all of that up would have
/// returned ([`Unit::returned`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Starved {
    pub free: Option<u64>,
    pub given_up: u64,
}

/// A unit that gave its inputs up: when, what the account said giving them
/// up returns ([`Unit::returned`]), and what was free before and after.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Released {
    pub unit: usize,
    pub began: Duration,
    pub claimed: u64,
    pub free: Option<(u64, u64)>,
}

/// What the allocator did with the budget: for the trace, whatever the
/// load's outcome.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Report {
    pub budget: Duration,
    /// Every piece of work started, in order.
    pub admitted: Vec<Admitted>,
    /// The work refused for good, in order: each unit's that left the work
    /// with a piece still offered, then the work still offered when the
    /// allocator stopped. None of it fit.
    pub refused: Vec<Refused>,
    /// The pieces in flight when the ending began, never measured.
    pub abandoned: Vec<Abandoned>,
    /// Every unit that gave its inputs up, in order.
    pub released: Vec<Released>,
    /// What settling the units' owed publications took, those settled
    /// when their units ran out of work with those settled at the stop.
    pub settling: Duration,
    /// When the allocator stopped, everything owed settled.
    pub ended: Duration,
    /// The allocator's own ending.
    pub ending: Ending,
}

/// The allocator's own work from the end of the last piece it performed to
/// its stop, beside the publications it settles: what it took, and what
/// was held back for it when that piece was started.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Ending {
    /// When the last piece performed ended; when the allocator began, with
    /// none.
    pub began: Duration,
    /// What the start of that piece held back for the allocator's own
    /// ending: a pass, and each unit's inputs given up.
    pub held: Duration,
    /// The passes since, and what deciding in them took.
    pub passes: usize,
    pub deciding: Duration,
    /// The pieces narrowed since, and what narrowing them took.
    pub narrowed: usize,
    pub narrowing: Duration,
    /// The units that gave their inputs up since, and what that took.
    pub released: usize,
    pub releasing: Duration,
    /// Waiting, once everything owed was settled, for the compiles of
    /// abandoned pieces to end.
    pub draining: Duration,
}

/// The allocator's own operations by class, each priced by what it has
/// taken in this load ([`seismic::Observed`]).
#[derive(Default)]
struct Own {
    /// A pass: deciding what starts, apart from what the pass then runs.
    deciding: seismic::Observed,
    /// One unit narrowing its piece and pricing the narrower one.
    narrowing: seismic::Observed,
    /// One unit giving up its inputs.
    releasing: seismic::Observed,
}

impl Own {
    /// A class's price, once it was observed.
    fn observed(class: &seismic::Observed) -> Option<Duration> {
        class.price().map(Duration::from_secs_f64)
    }

    /// What a pass is held to: its class's price, and before the first
    /// pass has ended the longest operation the load has completed, as any
    /// operation not yet observed ([`seismic::Quote::fits`]).
    fn pass(&self, longest: Duration) -> Duration {
        Self::observed(&self.deciding).unwrap_or(longest)
    }

    /// What one unit's narrowing is held to: its class's price, and before
    /// a piece was narrowed a pass's. Pricing the narrower piece is what a
    /// pass does for the unit whose piece just ran, and a pass does that
    /// and more.
    fn narrow(&self, longest: Duration) -> Duration {
        Self::observed(&self.narrowing).unwrap_or_else(|| self.pass(longest))
    }

    /// What `holders` giving their inputs up is held to: the class's price
    /// for each, once a give-up was observed. Before, freeing them is
    /// priced by the bytes it frees, what their inputs bind together by the
    /// one account ([`Unit::returned`]), at the rate the machine frees
    /// memory at ([`Unit::release_rate`]); without a rate, at what building
    /// them took ([`Unit::built`]): they free what that allocated and write
    /// nothing, so building bounds them. That bound held a DeepSeek V4.1
    /// load on GB10 to 33 s of builds for give-ups that take milliseconds,
    /// and it stopped with 15.5 s of its 60 unused.
    fn releases<U: Unit>(
        &self,
        units: &[U],
        holders: &[usize],
        rate: Option<f64>,
        longest: Duration,
    ) -> Duration {
        match (Self::observed(&self.releasing), rate) {
            (Some(price), _) => price.saturating_mul(holders.len() as u32),
            (None, Some(rate)) => {
                Duration::from_secs_f64(U::returned(units, holders) as f64 / rate)
            }
            (None, None) => holders.iter().fold(Duration::ZERO, |sum, holder| {
                sum.saturating_add(forecast(&units[*holder].built(), longest))
            }),
        }
    }
}

/// What the operations the units' quotes leave unpriced have taken in this
/// load, by the stage of the work they were part of. A quote's unpriced
/// operation is one the unit has not observed. A candidate's is admitted
/// at the longest operation the load has completed ([`forecast`]): a
/// bound, which ranks nothing; discovery's at what it is ranked at
/// ([`Unpriced::admitted`]). A unit's first point and its forms are wholly
/// unpriced (every point's and form's classes are first observed by that
/// very work) while challengers are mostly priced, so
/// work is ranked at what its stage's unpriced operations have taken in
/// this load, and at the bound until its stage has run one.
///
/// A conversion's unpriced operation is its coverage of the untimed points
/// it has not checked before ([`Stage::Promote`]): what it takes follows
/// the points, which the units of one kind ([`Unit::kind`]) share and units
/// of other kinds do not. A unit's conversions are ranked at what those of
/// its kind have taken, and at the bound until one of its kind has run: a
/// conversion of decode attention whose coverage builds histories of many
/// requests took 7.6 s ranked at the 0.05 s the projections' had taken.
#[derive(Default)]
struct Unpriced {
    classes: BTreeMap<(usize, &'static str), seismic::Observed>,
    /// Per-op duration of wholly unpriced `Stage::Discovery` pieces
    /// (`quote.priced == 0`, e.g. a unit's first discovery point), kept
    /// separate from partially priced tail discovery points whose residuals
    /// drop to 0 when weights are already resident.
    discovery_unpriced: seismic::Observed,
    /// Empirical actual-vs-priced totals for purely priced `Stage::Discovery`
    /// pieces (`quote.unpriced == 0 && !quote.priced.is_zero()`), calibrating
    /// subsequent discovery points when small-point quotes (e.g. M=1 decode)
    /// under-price heavier points (e.g. M=4096 prefill) by an order of magnitude.
    discovery_priced_actual: f64,
    discovery_priced_quoted: f64,
    /// Observed wall/charged duration of completed `Stage::Form` and
    /// `Stage::Measure` pieces: what an undiscovered unit must pay after
    /// discovery before it can yield step-time savings.
    search_piece: seismic::Observed,
}

impl Unpriced {
    fn class(stage: Stage, kind: &'static str) -> (usize, &'static str) {
        match stage {
            Stage::Discovery => (0, ""),
            Stage::Form => (1, ""),
            Stage::Measure => (2, ""),
            Stage::Promote => (3, kind),
            Stage::Confirm => (4, kind),
        }
    }

    /// What non-compile work of `stage` of a unit of `kind` quoted `quote` is
    /// expected to take.
    fn expected(
        &self,
        stage: Stage,
        kind: &'static str,
        quote: &Quote,
        longest: Duration,
    ) -> Duration {
        if stage == Stage::Discovery {
            if quote.priced.is_zero() {
                return match self
                    .discovery_unpriced
                    .price()
                    .or_else(|| {
                        self.classes
                            .get(&Self::class(stage, kind))
                            .and_then(seismic::Observed::price)
                    }) {
                    Some(price) => Duration::from_secs_f64(price * quote.unpriced as f64),
                    None => forecast(quote, longest),
                };
            }
            if quote.unpriced == 0 {
                let scale = if self.discovery_priced_quoted > 0. {
                    (self.discovery_priced_actual / self.discovery_priced_quoted).max(1.0)
                } else {
                    1.0
                };
                return Duration::try_from_secs_f64(quote.priced.as_secs_f64() * scale)
                    .unwrap_or(Duration::MAX);
            }
            return match self
                .classes
                .get(&Self::class(stage, kind))
                .and_then(seismic::Observed::price)
                .or_else(|| self.discovery_unpriced.price())
            {
                Some(price) => quote
                    .priced
                    .saturating_add(Duration::from_secs_f64(price * quote.unpriced as f64)),
                None => forecast(quote, longest),
            };
        }
        match self
            .classes
            .get(&Self::class(stage, kind))
            .and_then(seismic::Observed::price)
        {
            Some(price) => quote
                .priced
                .saturating_add(Duration::from_secs_f64(price * quote.unpriced as f64)),
            None => forecast(quote, longest),
        }
    }

    /// Observed mean duration of a search piece (`Stage::Form` / `Stage::Measure`),
    /// if one has completed in this load.
    fn search_piece_price(&self) -> Option<Duration> {
        self.search_piece.price().map(Duration::from_secs_f64)
    }

    /// Split `work`'s quote into its compile part (`work.forming`) and its
    /// non-compile (device) part so non-compile unpriced operations (witness,
    /// planning, coverage) are bounded by `longest` rather than `compiled`.
    fn split_work(work: &Work) -> (Quote, Quote) {
        let non_compile = Quote {
            priced: work.quote.priced.saturating_sub(work.forming.priced),
            unpriced: work.quote.unpriced.saturating_sub(work.forming.unpriced),
        };
        (work.forming, non_compile)
    }

    /// What `work` of a unit of `kind` is expected to take when ranked.
    fn expected_work(
        &self,
        work: &Work,
        kind: &'static str,
        longest: Duration,
        compiled: Duration,
    ) -> Duration {
        let (forming, device) = Self::split_work(work);
        let compile = forecast(&forming, longest.max(compiled));
        let rest = self.expected(work.stage, kind, &device, longest);
        compile.saturating_add(rest)
    }

    /// What `work` of a unit of `kind` is admitted at ([`seismic::Quote::fits`]):
    /// returns `(compile, device)`. Compile unpriced operations are bounded by
    /// `longest.max(compiled)`, while non-compile unpriced operations are
    /// bounded by `longest` (and discovery's at what discovery has taken in
    /// this load).
    fn admitted_work(
        &self,
        work: &Work,
        kind: &'static str,
        longest: Duration,
        compiled: Duration,
    ) -> (Duration, Duration) {
        let (forming, device) = Self::split_work(work);
        let compile = forecast(&forming, longest.max(compiled));
        let rest = match work.stage {
            Stage::Discovery => self.expected(work.stage, kind, &device, longest),
            Stage::Form | Stage::Measure | Stage::Promote | Stage::Confirm => {
                forecast(&device, longest)
            }
        };
        (compile, rest)
    }

    /// Total admitted duration of `work` (`compile + device`).
    fn admitted(
        &self,
        work: &Work,
        kind: &'static str,
        longest: Duration,
        compiled: Duration,
    ) -> Duration {
        let (compile, device) = self.admitted_work(work, kind, longest, compiled);
        compile.saturating_add(device)
    }

    /// Work of `stage` of a unit of `kind` quoted `quote` took `took`, its
    /// compile included: what it took past its priced part is its unpriced
    /// operations'.
    fn observe(&mut self, stage: Stage, kind: &'static str, quote: &Quote, took: Duration) {
        if stage == Stage::Discovery {
            if quote.unpriced > 0 {
                let per_op = took.saturating_sub(quote.priced).as_secs_f64()
                    / quote.unpriced as f64;
                if quote.priced.is_zero() {
                    self.discovery_unpriced.observe(per_op);
                } else {
                    self.classes
                        .entry(Self::class(stage, kind))
                        .or_default()
                        .observe(per_op);
                }
            } else if !quote.priced.is_zero() {
                self.discovery_priced_actual += took.as_secs_f64();
                self.discovery_priced_quoted += quote.priced.as_secs_f64();
            }
            return;
        }
        if matches!(stage, Stage::Form | Stage::Measure) {
            self.search_piece.observe(took.as_secs_f64());
        }
        if quote.unpriced > 0 {
            self.classes
                .entry(Self::class(stage, kind))
                .or_default()
                .observe(took.saturating_sub(quote.priced).as_secs_f64() / quote.unpriced as f64);
        }
    }
}

/// `unit` gives up its inputs: an operation of the allocator's own, timed
/// in its class, and reported with what the account said it returns and
/// what was free before and after. Returns what it took.
fn give_up_inputs<U: Unit>(
    units: &mut [U],
    unit: usize,
    context: &mut U::Context,
    clock: &impl Clock,
    own: &mut Own,
    report: &mut Report,
) -> Duration {
    let claimed = U::returned(units, &[unit]);
    let before = U::free(context);
    let began = clock.now();
    units[unit].release(context);
    let took = clock.now().saturating_sub(began);
    report.released.push(Released {
        unit,
        began,
        claimed,
        free: before.zip(U::free(context)),
    });
    own.releasing.observe(took.as_secs_f64());
    report.ending.released += 1;
    report.ending.releasing += took;
    took
}

impl Report {
    /// Budget left when the allocator stopped.
    pub fn unused(&self) -> Duration {
        self.budget.saturating_sub(self.ended)
    }

    /// Time past the budget when the allocator stopped: at most what the
    /// work in flight when the budget ended took.
    pub fn overrun(&self) -> Duration {
        self.ended.saturating_sub(self.budget)
    }
}

/// What work is taken to last: its price, with each unpriced operation at
/// the longest operation completed, as in a candidate's admission.
fn forecast(quote: &Quote, longest: Duration) -> Duration {
    u32::try_from(quote.unpriced)
        .ok()
        .and_then(|unpriced| longest.checked_mul(unpriced))
        .map_or(Duration::MAX, |unpriced| {
            quote.priced.saturating_add(unpriced)
        })
}

/// When the device, free at `now`, is done with `jobs`, each ready for it
/// at its first time and taking its second: it takes them in the order
/// they are ready, the first given among equals, each when it is ready and
/// the ones before it are done.
fn device_ends(now: Duration, mut jobs: Vec<(Duration, Duration)>) -> Duration {
    jobs.sort_by_key(|(ready, _)| *ready);
    jobs.iter().fold(now, |free, (ready, device)| {
        free.max(*ready).saturating_add(*device)
    })
}

/// What is owed when the allocator stops, once each unit `working` has run
/// one more piece: its own ending, and what every unit owes, where units
/// with work in flight will have worked too.
fn compute_owed<U: Unit>(
    units: &[U],
    ending: &[Duration],
    flying: impl Fn(usize) -> bool,
    longest: Duration,
) -> Vec<Duration> {
    let base_unit_owed = (0..units.len())
        .map(|unit| forecast(&units[unit].owed(flying(unit)), longest))
        .collect::<Vec<_>>();
    let base_owed = base_unit_owed
        .iter()
        .copied()
        .fold(Duration::ZERO, Duration::saturating_add);
    (0..units.len())
        .map(|working| {
            let sum = if flying(working) {
                base_owed
            } else {
                let worked = forecast(&units[working].owed(true), longest);
                let base = base_unit_owed[working];
                if base_owed < Duration::MAX {
                    base_owed.saturating_sub(base).saturating_add(worked)
                } else if worked >= base {
                    Duration::MAX
                } else {
                    base_unit_owed
                        .iter()
                        .enumerate()
                        .filter(|(unit, _)| *unit != working)
                        .fold(worked, |acc, (_, &value)| acc.saturating_add(value))
                }
            };
            ending[working].saturating_add(sum)
        })
        .collect()
}

/// Spend `total` on the units' work, starting only work whose price fits
/// what remains. `longest` is the longest single non-compile operation the
/// load completed before the allocator began; `compiled` is the longest
/// single compile completed before it began (e.g. mandatory `census`), which
/// bounds compile stages without seeding non-compile operations (`own.pass`,
/// `Stage::Discovery`). The report is complete whether or not a unit's work
/// fails.
pub(crate) fn allocate<U: Unit>(
    units: &mut [U],
    context: &mut U::Context,
    clock: &impl Clock,
    workers: &mut impl Workers<U>,
    total: Duration,
    mut longest: Duration,
    mut compiled: Duration,
) -> (Report, Result<(), U::Failure>) {
    let mut report = Report {
        budget: total,
        ..Report::default()
    };
    let mut sealed = vec![false; units.len()];
    // Units that left the work: none of their work can ever start again.
    let mut departed = vec![false; units.len()];
    // Units whose next piece does not fit the bytes free with every other
    // unit's inputs given up, and the room then: nothing changes that until
    // a piece runs.
    let mut starved = vec![None::<Starved>; units.len()];
    // Units whose next piece's compile needs more threads than are free:
    // nothing changes that until a compile ends.
    let mut crowded = vec![false; units.len()];
    // Units whose next piece holds bytes of a price not yet observed while
    // another such piece is in flight: nothing changes that until a piece
    // runs or a compile ends.
    let mut alone = vec![false; units.len()];
    // In the order admitted.
    let mut flights = Vec::<Flight>::new();
    // The allocator's own operations, priced as they are observed.
    let mut own = Own::default();
    // What an operation the units' quotes leave unpriced has taken, by
    // stage: what such work is expected to take when it is ranked.
    let mut expected = Unpriced::default();
    let mut effort = vec![Duration::ZERO; units.len()];
    let mut discovery_effort = vec![Duration::ZERO; units.len()];
    // Units settled since their last piece of work.
    let mut published = vec![false; units.len()];
    // When the pass before this one began, and what of the time since was
    // not its deciding: work performed, waits, and operations of the
    // allocator's other classes.
    let mut opened = None::<Duration>;
    let mut apart = Duration::ZERO;
    // Worst observed ratio `actual / priced` for priced compiles >= 250 ms,
    // and worst additive excess `actual - priced` for sub-250 ms cache hits.
    // Separating the two prevents OS scheduling jitter on a 10 ms cache hit
    // (e.g. 170 ms / 10 ms = 17x) from inflating multi-second compiles, while
    // still bounding true compile overruns proportionally to their forecast.
    let mut compile_overrun = 1.0_f64;
    let mut compile_excess = Duration::ZERO;
    // Track optional compiles observed during this search separately from any
    // initial prior so once optional compiles land, `compiled` reflects actual
    // optional search compiles rather than staying pinned at a prior outlier.
    let mut observed_compiled = None::<Duration>;
    let began = clock.now();
    report.ending.began = began;
    // Full optional search budget used to compute each unit's soft
    // proportional allowance under its unified workload share.
    let optional_budget = total.saturating_sub(began);
    // Refresh the workload objective at t=0 (seeding shares from physics-based
    // estimates) and whenever a unit finishes discovery or departs.
    let mut needs_refresh = true;
    let outcome = loop {
        let opening = clock.now();
        if let Some(opened) = opened {
            let deciding = opening.saturating_sub(opened).saturating_sub(apart);
            own.deciding.observe(deciding.as_secs_f64());
            report.ending.passes += 1;
            report.ending.deciding += deciding;
        }
        opened = Some(opening);
        apart = Duration::ZERO;
        let ended = workers.ended();
        if !ended.is_empty() {
            crowded.fill(false);
            alone.fill(false);
        }
        let landed = ended.into_iter().try_for_each(|ended| {
            let max_observed = observed_compiled.map_or(ended.2, |prev| prev.max(ended.2));
            observed_compiled = Some(max_observed);
            compiled = max_observed;
            land(
                units,
                context,
                &mut flights,
                &mut compile_overrun,
                &mut compile_excess,
                ended,
            )
        });
        if let Err(failure) = landed {
            break Err(failure);
        }
        let flying = |unit: usize| flights.iter().any(|flight| flight.unit == unit);
        // The objective includes every active unit plus any unit that left
        // after completing discovery: discovered units contribute measured
        // times and undiscovered units contribute calibrated estimates.
        if needs_refresh {
            let active = (0..units.len())
                .map(|unit| !departed[unit] || units[unit].discovered())
                .collect::<Vec<_>>();
            if let Err(failure) = U::refresh(units, &active, context) {
                break Err(failure);
            }
            needs_refresh = false;
        }
        let offers = units
            .iter()
            .enumerate()
            .filter(|(unit, _)| !sealed[*unit] && !departed[*unit] && !flying(*unit))
            .filter_map(|(unit, offered)| offered.next().map(|work| (unit, work)))
            .collect::<Vec<_>>();
        // A unit that will be given no more work, sealed or with none left,
        // has its final choice: what it owes is settled once every active peer
        // has finished discovery so later objective refreshes cannot strand
        // an already-settled unit on pre-discovery weights.
        let all_discovered = units
            .iter()
            .enumerate()
            .all(|(u, unit)| departed[u] || unit.discovered());
        let mut failed = None;
        if all_discovered {
            for unit in 0..units.len() {
                if published[unit]
                    || flying(unit)
                    || offers.iter().any(|(offering, _)| *offering == unit)
                {
                    continue;
                }
                published[unit] = true;
                if units[unit].owed(false) == Quote::default() {
                    continue;
                }
                let settling = clock.now();
                let outcome = units[unit].settle(context);
                let took = clock.now().saturating_sub(settling);
                report.settling += took;
                apart += took;
                if let Err(failure) = outcome {
                    failed = Some(failure);
                    break;
                }
            }
        }
        if let Some(failure) = failed {
            break Err(failure);
        }
        let now = clock.now();
        let remaining = total.saturating_sub(now);
        // The allocator's own ending once `working` has run one more
        // piece: the pass that finds nothing more to start, and every unit
        // that then holds inputs giving them up, `working` among them.
        // A unit that holds none now is held to the class's price alone:
        // what its piece builds is in the piece's own price.
        let holders = (0..units.len())
            .filter(|unit| units[*unit].holding() > 0)
            .collect::<Vec<_>>();
        let releases = own.releases(units, &holders, U::release_rate(context), longest);
        let ending = (0..units.len())
            .map(|working| {
                let joining = if units[working].holding() == 0 {
                    Own::observed(&own.releasing).unwrap_or_default()
                } else {
                    Duration::ZERO
                };
                own.pass(longest)
                    .saturating_add(releases)
                    .saturating_add(joining)
            })
            .collect::<Vec<_>>();
        // What is owed when the allocator stops, once `working` has run
        // one more piece: its own ending, and what the units owe, where
        // the units with work in flight will have worked too.
        let owed = compute_owed(units, &ending, &flying, longest);
        // The ending begins at the earliest cutoff of the pieces in flight
        // ([`Unit::perform`]): from then what they would measure and what
        // is owed after it no longer fit, whatever their compiles do.
        let concluding = flights
            .iter()
            .map(|flight| total.saturating_sub(owed[flight.unit]))
            .min();
        // A piece that needs more bytes than the load's optional work may
        // ever hold, its own unit's inputs with what it adds to them, is
        // refused for the load: nothing another unit gives up changes it.
        let capacity = U::capacity(context);
        let barred = (0..units.len())
            .map(|unit| {
                offers.iter().any(|(offering, work)| {
                    *offering == unit
                        && capacity.is_some_and(|capacity| {
                            units[unit].holding().saturating_add(
                                work.footprint.forecast(units[unit].largest_footprint()),
                            ) > capacity
                        })
                })
            })
            .collect::<Vec<_>>();
        // A unit with no work that can still start holds no inputs while
        // other work can: what remains only shrinks, so work that does not
        // fit it alone never will, and work refused for the load for its
        // bytes never starts. When no unit's work can start and none is in
        // flight, the allocator is at its stop: the pieces offered are
        // narrowed to what is left with their inputs as they are, and what
        // is held leaves when everything owed is settled.
        let startable = (0..units.len())
            .map(|unit| {
                !barred[unit]
                    && offers.iter().any(|(offering, work)| {
                        *offering == unit
                            && expected.admitted(
                                work,
                                units[unit].kind(),
                                longest,
                                compiled,
                            ) <= remaining.saturating_sub(owed[unit])
                    })
            })
            .collect::<Vec<_>>();
        if !flights.is_empty() || startable.iter().any(|startable| *startable) {
            for unit in 0..units.len() {
                if !flying(unit) && !startable[unit] && units[unit].holding() > 0 {
                    apart +=
                        give_up_inputs(units, unit, context, clock, &mut own, &mut report);
                }
            }
        }
        // An operation whose bytes a unit has not observed is held to the
        // most a piece of that unit has added: what another unit builds
        // says nothing of it.
        //
        // This is where compiles are bounded by memory: a piece's bytes
        // count from when its compile starts, and its footprint is priced
        // from what its unit's pieces were observed to add to everything
        // the load holds, the process's host bytes with the device's
        // charges, so what a compile holds and leaves held is in it.
        let flying_bytes = flights.iter().fold(0u64, |sum, flight| {
            sum.saturating_add(
                flight
                    .work
                    .footprint
                    .forecast(units[flight.unit].largest_footprint()),
            )
        });
        // What the compiles in flight hold on the host, which no piece's
        // footprint prices: a compile that has ended holds nothing more.
        let flying_compiles = flights
            .iter()
            .filter(|flight| flight.formed.is_none())
            .fold(0u64, |sum, flight| sum.saturating_add(flight.compile_host));
        // A dependant's discovery reads nothing of its prerequisites. Its
        // other work reads their choices, once their defaults are measured,
        // no lead of theirs awaits conversion and no work of theirs is in
        // flight.
        let settled = |unit: usize| {
            units[unit].prerequisites().iter().all(|prerequisite| {
                sealed[*prerequisite]
                    || !(flying(*prerequisite)
                        || offers.iter().any(|(offering, work)| {
                            offering == prerequisite
                                && matches!(work.stage, Stage::Discovery | Stage::Promote)
                        }))
            })
        };
        // The device's queue: each piece in flight, when it is ready for
        // the device (now, once its compile has ended) and the device time
        // admitted with it.
        let queue = flights
            .iter()
            .map(|flight| {
                let ready = match flight.formed {
                    Some(_) => now,
                    None => flight.forming_ends.max(now),
                };
                (ready, flight.device)
            })
            .collect::<Vec<_>>();
        let ahead = |work: &Work| work.forming != Quote::default();
        // When a new piece would be ready for the device were it started
        // now, and the device time it takes.
        let job = |unit: usize, work: &Work| {
            let (compile, device) =
                expected.admitted_work(work, units[unit].kind(), longest, compiled);
            if ahead(work) {
                (now.saturating_add(compile), device)
            } else {
                (now, compile.saturating_add(device))
            }
        };
        // A compile cannot be interrupted, and abandoned at the ending it is
        // waited for. Priced compiles are bounded proportionally by the worst
        // observed compile overrun ratio (`compile_overrun`); unpriced compiles
        // are bounded by the longest compile observed (`compiled`).
        let compile_bound = |work: &Work| {
            if work.forming.unpriced > 0 {
                forecast(&work.forming, longest.max(compiled)).max(compiled)
            } else {
                let scaled = Duration::try_from_secs_f64(
                    work.forming.priced.as_secs_f64() * compile_overrun,
                )
                .unwrap_or(Duration::MAX);
                scaled.max(work.forming.priced.saturating_add(compile_excess))
            }
        };
        // The one admission rule over the whole queue: everything admitted,
        // the new piece in its place among it, and what is owed after end
        // within the budget; and a piece's compile ends within it.
        let fits = |unit: usize, work: &Work| {
            let mut jobs = queue.clone();
            jobs.push(job(unit, work));
            device_ends(now, jobs).saturating_add(owed[unit]) <= total
                && (!ahead(work) || now.saturating_add(compile_bound(work)) <= total)
        };
        let (fitting, refused): (Vec<_>, Vec<_>) = offers
            .iter()
            .copied()
            .filter(|(unit, work)| work.stage == Stage::Discovery || settled(*unit))
            .partition(|(unit, work)| {
                starved[*unit].is_none() && !barred[*unit] && fits(*unit, work)
            });
        // At the ending nothing more is admitted or measured: what is in
        // flight is abandoned, and every offer still standing is refused.
        if concluding.is_some_and(|concluding| now >= concluding) {
            let standing = fitting.into_iter().chain(refused).collect();
            report.refused.extend(refuse(units, context, standing, &starved, &barred));
            break Ok(());
        }
        // When a piece's compile is due to start: so that the piece is
        // ready when the device is done with the pieces ready before it.
        let due = |unit: usize, work: &Work| {
            let (ready, _) = job(unit, work);
            let before = queue
                .iter()
                .copied()
                .filter(|(queued, _)| *queued <= ready)
                .collect();
            device_ends(now, before).saturating_sub(ready.saturating_sub(now))
        };
        // A compile not yet due waits, as does one whose threads are taken:
        // the device meanwhile takes other work. Candidate work waits for
        // the objective.
        let earliest = fitting
            .iter()
            .filter(|(unit, work)| ahead(work) && !crowded[*unit])
            .map(|(unit, work)| due(*unit, work))
            .filter(|due| *due > now)
            .min();
        let fitting = fitting
            .into_iter()
            .filter(|(unit, work)| !ahead(work) || (!crowded[*unit] && due(*unit, work) <= now))
            .filter(|(unit, _)| !alone[*unit])
            .collect::<Vec<_>>();
        // Expected cost of a unit's first search piece (`Stage::Form` /
        // `Stage::Measure`): discovery by itself yields zero step-time savings
        // until the unit also pays for at least one candidate evaluation, so
        // ranking discovery without this floor makes tiny-share units'
        // discovery appear 100x cheaper than top-share units' `Stage::Form` /
        // `Stage::Measure` and starves promotions on large cold-cache models.
        // Prefer the minimum `expected_work` of search pieces currently
        // competing in `fitting` / `flights` over the historical `search_piece`
        // mean so one fast zero-compile `Stage::Form` (e.g. 14 ms) cannot
        // collapse `search_floor` while real compiling `Stage::Form` /
        // `Stage::Measure` offers remain priced at seconds.
        let search_floor = fitting
            .iter()
            .filter(|(_, work)| matches!(work.stage, Stage::Form | Stage::Measure))
            .map(|(unit, work)| {
                expected.expected_work(work, units[*unit].kind(), longest, compiled)
            })
            .chain(
                flights
                    .iter()
                    .filter(|flight| matches!(flight.work.stage, Stage::Form | Stage::Measure))
                    .map(|flight| {
                        flight
                            .forming_ends
                            .saturating_sub(flight.began)
                            .saturating_add(flight.device)
                    }),
            )
            .min()
            .or_else(|| expected.search_piece_price())
            .unwrap_or(Duration::ZERO);
        const DISCOVERY_OPPORTUNITY: f64 = 1.0;
        let priority = |(unit, work): &(usize, Work)| {
            let price = expected.expected_work(
                work,
                units[*unit].kind(),
                longest,
                compiled,
            );
            let share = units[*unit].share();
            if work.stage == Stage::Discovery {
                let opportunity = share * DISCOVERY_OPPORTUNITY;
                return if opportunity > 0. {
                    discovery_effort[*unit]
                        .saturating_add(price)
                        .saturating_add(search_floor)
                        .max(Duration::from_nanos(1))
                        .as_secs_f64()
                        / opportunity
                } else {
                    f64::INFINITY
                };
            }
            let opportunity = share * work.opportunity;
            if opportunity > 0. {
                // Conversions (`Promote` / `Confirm`) cash in an already-measured
                // lead; rank them by marginal seconds to full publication per
                // unit of realizable exposed service gain rather than penalizing
                // them for sunk exploration effort. Exploration pieces include
                // `discovery_effort` alongside `effort` so discovered and
                // undiscovered peers of equal share are compared on the same
                // total-effort-to-value scale (discovery + search).
                let numerator = if matches!(work.stage, Stage::Promote | Stage::Confirm) {
                    price
                } else {
                    discovery_effort[*unit]
                        .saturating_add(effort[*unit])
                        .saturating_add(price)
                };
                numerator.max(Duration::from_nanos(1)).as_secs_f64() / opportunity
            } else {
                f64::INFINITY
            }
        };
        let active_share: f64 = (0..units.len())
            .filter(|unit| !departed[*unit])
            .map(|unit| units[unit].share().max(0.))
            .sum();
        // Soft proportional per-unit budget cap over the full optional budget:
        // once a unit has run at least one piece in its stage and its next
        // piece would push it past its unified proportional share of the
        // budget, it yields to any peer still within allowance. A unit's first
        // discovery or first search piece is admitted within 2x its
        // proportional allowance (including `search_floor` for starting
        // discovery) so tiny-share tail units whose discovery + search vastly
        // exceeds their share cannot lock out high-share units via a free
        // first-piece exemption. Once all remaining peers are over allowance,
        // over-allowance units resume normally so zero budget goes unused.
        // Conversions (`Promote` / `Confirm`) are never gated by allowance so
        // an already-measured winner is never discarded at budget expiry.
        let over_allowance = |&(unit, ref work): &(usize, Work)| {
            if matches!(work.stage, Stage::Promote | Stage::Confirm) {
                return false;
            }
            let share = units[unit].share();
            if share <= 0. {
                return true;
            }
            if active_share <= 0. {
                return false;
            }
            let total_spent = discovery_effort[unit].saturating_add(effort[unit]);
            let price = expected.expected_work(
                work,
                units[unit].kind(),
                longest,
                compiled,
            );
            let allowance = Duration::try_from_secs_f64(
                optional_budget.as_secs_f64() * (share / active_share),
            )
            .unwrap_or(Duration::MAX);
            if work.stage == Stage::Discovery {
                if discovery_effort[unit].is_zero() {
                    return total_spent
                        .saturating_add(price)
                        .saturating_add(search_floor)
                        > allowance.saturating_mul(2);
                }
                return total_spent.saturating_add(price) > allowance;
            }
            if effort[unit].is_zero() {
                return total_spent.saturating_add(price) > allowance.saturating_mul(2);
            }
            total_spent.saturating_add(price) > allowance
        };
        let value = |offer: &(usize, Work)| -priority(offer);
        let converting = fitting.iter().any(|offer| {
            matches!(offer.1.stage, Stage::Promote | Stage::Confirm)
                && priority(offer).is_finite()
        });
        let eligible = fitting
            .iter()
            .filter(|offer| priority(offer).is_finite())
            .filter(|(_, work)| {
                !converting || matches!(work.stage, Stage::Promote | Stage::Confirm)
            });
        let any_within_allowance = eligible.clone().any(|offer| !over_allowance(offer));
        let choice = eligible
            .filter(|offer| !any_within_allowance || !over_allowance(offer))
            .fold(None, |best: Option<&(usize, Work)>, offer| match best {
                Some(best) => {
                    let bp = priority(best);
                    let op = priority(offer);
                    if bp < op
                        || (bp == op
                            && !(best.1.stage != Stage::Discovery
                                && offer.1.stage == Stage::Discovery))
                    {
                        Some(best)
                    } else {
                        Some(offer)
                    }
                }
                None => Some(offer),
            })
            .copied();
        // The chosen piece starts only if its bytes fit what is free. When
        // they do not, the unit whose own next work is worth least gives
        // its inputs up; with none left to give, the piece is not started.
        // Bytes of a price not yet observed: in the device's domain a
        // footprint with an unpriced part whose unit has run no piece, in
        // the host's a unit that has run no piece, or a compile before any
        // compile's bytes were seen. Nothing says what such a piece adds,
        // so no room can be divided by it: it runs with no other such
        // piece in flight, on the room as measured, and what it added is
        // then its kind's price.
        let unpriced = choice.is_some_and(|(unit, work)| {
            let device = U::free(context).is_some()
                && work.footprint.unpriced > 0
                && units[unit].largest_footprint().is_none();
            let host_apart = U::host_free(context) != HostRoom::Unbounded;
            let host = host_apart && units[unit].host_footprint(context).is_none();
            let compile = (host_apart || U::shares_host(context))
                && ahead(&work)
                && U::compile_host(context).max(workers.compile_host()) == 0;
            device || host || compile
        });
        if let Some((unit, _)) = choice {
            if unpriced && flights.iter().any(|flight| flight.unpriced) {
                alone[unit] = true;
                continue;
            }
        }
        if let Some((unit, work)) = choice {
            let largest = units[unit].largest_footprint();
            // Where host RAM is a domain of its own, the piece's host
            // bytes fit what is free of it beside the pieces in flight:
            // what is held now, as measured, with the whole price of every
            // piece in flight, which is no less than what each has yet to
            // add.
            let host = units[unit].host_footprint(context).unwrap_or(0);
            let flying_host = flights.iter().fold(flying_compiles, |sum, flight| {
                sum.saturating_add(units[flight.unit].host_footprint(context).unwrap_or(0))
            });
            // What is free for the piece once `returned` more is: the pieces
            // in flight and, where the ceiling is shared, the compiles' host
            // bytes are taken from what is free with it.
            let extra = U::shared_host(context, flying_compiles);
            let free = |context: &U::Context, returned: u64| {
                U::free(context).map(|free| {
                    free.saturating_add(returned).saturating_sub(flying_bytes).saturating_sub(extra)
                })
            };
            let device_fits = |context: &U::Context, returned: u64| {
                work.footprint.fits(free(context, returned), largest)
            };
            let host_fits = |context: &U::Context, returned: u64| {
                U::host_free(context).admits_with(host, flying_host, returned)
            };
            // Before any unit gives up inputs it would build again, the
            // load gives back what it holds for nothing.
            if !device_fits(context, 0) || !host_fits(context, 0) {
                U::reclaim(context);
            }
            let need_device = !device_fits(context, 0);
            let need_host = !host_fits(context, 0);
            if need_device || need_host {
                let worth = |holder: usize| {
                    offers
                        .iter()
                        .find(|(offering, _)| *offering == holder)
                        .map_or(f64::NEG_INFINITY, value)
                };
                // What a unit not in flight holds for work to come: the
                // programs it formed and its inputs.
                let holders = (0..units.len())
                    .filter(|holder| {
                        *holder != unit
                            && !flying(*holder)
                            && (units[*holder].programs() > 0 || units[*holder].holding() > 0)
                    })
                    .collect::<Vec<_>>();
                // Nothing is given up for a piece that would not fit even
                // with everything given up: what that returns, by the one
                // account. Inputs the piece's own unit binds beside them
                // stay, and return nothing. What the load holds spare is
                // dropped only when the units' give-ups fall short and it
                // makes up the rest.
                let given_up = holders
                    .iter()
                    .fold(U::returned(units, &holders), |sum, holder| {
                        sum.saturating_add(units[*holder].programs())
                    });
                let given_up_host = holders.iter().fold(0u64, |sum, holder| {
                    sum.saturating_add(units[*holder].host_holding(context))
                });
                let spare = U::spare(context);
                let host_apart = U::host_free(context) != HostRoom::Unbounded;
                let (device_spare, host_spare) = if host_apart { (0, spare) } else { (spare, 0) };
                let holders_fit =
                    device_fits(context, given_up) && host_fits(context, given_up_host);
                let spare_fits = device_fits(context, given_up.saturating_add(device_spare))
                    && host_fits(context, given_up_host.saturating_add(host_spare));
                // Only evict holders that relieve a domain currently short:
                // when VRAM already fits and only host RAM is short, GPU-only
                // programs and inputs free zero host RAM and stay untouched.
                let victim = if !holders_fit {
                    None
                } else if need_device {
                    // A holder whose giving up returns nothing while the others
                    // keep theirs waits behind one whose giving up returns some:
                    // what several bind returns when the last of them gives up.
                    let returning = holders
                        .iter()
                        .copied()
                        .filter(|holder| {
                            units[*holder].programs() > 0 || U::returned(units, &[*holder]) > 0
                        })
                        .collect::<Vec<_>>();
                    (if returning.is_empty() { holders } else { returning })
                        .into_iter()
                        .min_by(|left, right| worth(*left).total_cmp(&worth(*right)))
                } else {
                    holders
                        .into_iter()
                        .filter(|holder| units[*holder].host_holding(context) > 0)
                        .min_by(|left, right| worth(*left).total_cmp(&worth(*right)))
                };
                // The unit whose own next work is worth least gives up
                // first: under device pressure its programs, and when it
                // holds none, its inputs; under host-only pressure its
                // inputs (GPU programs hold no host RAM).
                match victim {
                    Some(victim) if need_device && units[victim].programs() > 0 => {
                        units[victim].give_up(context);
                    }
                    Some(victim) => {
                        apart +=
                            give_up_inputs(units, victim, context, clock, &mut own, &mut report);
                    }
                    None if spare > 0 && spare_fits => {
                        U::drop_spare(context);
                    }
                    None => {
                        starved[unit] = Some(Starved {
                            free: free(context, 0),
                            given_up: given_up.saturating_add(device_spare),
                        })
                    }
                }
                continue;
            }
        }
        // A piece started seals what its unit reads.
        let mut start = |units: &[U], unit: usize, work: &Work| {
            if work.stage != Stage::Discovery {
                for prerequisite in units[unit].prerequisites() {
                    sealed[prerequisite] = true;
                }
            }
        };
        // The chosen piece's compile starts; the device then takes the
        // admitted work that is ready for it before anything new.
        let forming = choice
            .filter(|(_, work)| ahead(work))
            .and_then(|(unit, work)| Some((unit, work, units[unit].forming()?)));
        let ready = flights.iter().position(|flight| flight.formed.is_some());
        // A compile whose threads are taken is not started on them: the
        // unit waits for a compile to end, and the next choice is made
        // without it.
        if let Some((unit, _, forming)) = &forming {
            if workers.needs(forming) > workers.free() {
                crowded[*unit] = true;
                continue;
            }
        }
        // A compile holds host memory of its own on every thread it runs
        // on, while it runs. Where host RAM is a domain of its own, a
        // compile starts only if that fits beside the compiles in flight:
        // this, not the threads the host has, is then what bounds how many
        // run at once. One that does not fit waits for a compile to end;
        // with none in flight, the load first returns what it holds for
        // nothing, and the piece is refused if that is not enough.
        // A thread's compile is priced at the most one was seen to hold:
        // by the load before its optional work, or by a burst of it.
        let compile_host = forming.as_ref().map_or(0, |(_, _, forming)| {
            U::compile_host(context)
                .max(workers.compile_host())
                .saturating_mul(workers.needs(forming) as u64)
        });
        if let Some((unit, work, _)) = &forming {
            let piece = units[*unit]
                .host_footprint(context)
                .unwrap_or(0)
                .saturating_add(compile_host);
            let flying = flights.iter().fold(flying_compiles, |sum, flight| {
                sum.saturating_add(units[flight.unit].host_footprint(context).unwrap_or(0))
            });
            let fits = |context: &U::Context, device_returned: u64, host_returned: u64| {
                let device = work
                    .footprint
                    .forecast(units[*unit].largest_footprint())
                    .saturating_add(flying_bytes);
                let extra = U::shared_host(context, compile_host.saturating_add(flying_compiles));
                U::host_free(context).admits_with(piece, flying, host_returned)
                    && U::free(context).is_none_or(|free| {
                        device.saturating_add(extra) <= free.saturating_add(device_returned)
                    })
            };
            if !fits(context, 0, 0) {
                if !flights.is_empty() {
                    crowded[*unit] = true;
                    continue;
                }
                U::reclaim(context);
                if !fits(context, 0, 0) {
                    let spare = U::spare(context);
                    let host_apart = U::host_free(context) != HostRoom::Unbounded;
                    let (device_spare, host_spare) = if host_apart { (0, spare) } else { (spare, 0) };
                    if spare > 0 && fits(context, device_spare, host_spare) {
                        U::drop_spare(context);
                        continue;
                    }
                    // Its compile's host bytes: nothing was given up for them.
                    starved[*unit] = Some(Starved {
                        free: U::free(context),
                        given_up: 0,
                    });
                    continue;
                }
            }
        }
        let (unit, work, began, formed) = match (forming, ready, choice) {
            (Some((unit, work, forming)), _, _) => {
                start(units, unit, &work);
                workers.start(unit, forming);
                let (compile, device) = expected.admitted_work(
                    &work,
                    units[unit].kind(),
                    longest,
                    compiled,
                );
                flights.push(Flight {
                    unit,
                    work,
                    began: now,
                    forming_ends: now.saturating_add(compile),
                    device,
                    formed: None,
                    compile_host,
                    unpriced,
                });
                continue;
            }
            (None, Some(ready), _) => {
                let flight = flights.remove(ready);
                (flight.unit, flight.work, flight.began, flight.formed)
            }
            (None, None, Some((unit, work))) => {
                start(units, unit, &work);
                (unit, work, now, None)
            }
            (None, None, None) if flights.is_empty() => {
                // Nothing starts as offered. A piece refused for its
                // seconds is offered again with a challenger fewer, until
                // it fits what is left or has one challenger: the piece
                // worth the most first, and each only while its narrowing
                // and everything owed after it fit what is left.
                let mut narrowing = refused
                    .iter()
                    .filter(|(unit, _)| starved[*unit].is_none() && !barred[*unit])
                    .map(|offer| (offer.0, value(offer)))
                    .collect::<Vec<_>>();
                narrowing.sort_by(|left, right| right.1.total_cmp(&left.1));
                let mut narrowed = false;
                for (unit, _) in narrowing {
                    let began = clock.now();
                    if began
                        .saturating_add(own.narrow(longest))
                        .saturating_add(owed[unit])
                        > total
                    {
                        continue;
                    }
                    if !units[unit].narrow(context) {
                        continue;
                    }
                    // The narrower piece is priced here, in its class.
                    let _ = units[unit].next();
                    let took = clock.now().saturating_sub(began);
                    own.narrowing.observe(took.as_secs_f64());
                    report.ending.narrowed += 1;
                    report.ending.narrowing += took;
                    apart += took;
                    narrowed = true;
                }
                if narrowed {
                    continue;
                }
                // What remains only shrinks: a unit whose piece was refused
                // for its bytes, with nothing left to give up for it, and a
                // unit of the objective still undiscovered can never start
                // again. They leave the work, and the others go on.
                let bytes = |unit: usize| starved[unit].is_some() || barred[unit];
                let leaving = (0..units.len())
                    .filter(|unit| {
                        !departed[*unit]
                            && (!units[*unit].discovered()
                                || offers
                                    .iter()
                                    .any(|(offering, _)| offering == unit && bytes(*unit)))
                    })
                    .collect::<Vec<_>>();
                if !leaving.is_empty() {
                    let standing = offers
                        .iter()
                        .copied()
                        .filter(|(unit, _)| leaving.contains(unit))
                        .collect();
                    report.refused.extend(refuse(units, context, standing, &starved, &barred));
                    for unit in leaving {
                        departed[unit] = true;
                    }
                    needs_refresh = true;
                    continue;
                }
                report.refused.extend(refuse(units, context, refused, &starved, &barred));
                break Ok(());
            }
            // Work is in flight and nothing can start now: wait for a
            // compile to end, for the first compile that waits to be due,
            // or for the ending.
            (None, None, None) => {
                let waiting = clock.now();
                let until = earliest.into_iter().chain(concluding).min();
                let ended = workers.wait(until.map(|until| until.saturating_sub(now)));
                apart += clock.now().saturating_sub(waiting);
                let Some(ended) = ended else {
                    continue;
                };
                crowded.fill(false);
                alone.fill(false);
                let max_observed = observed_compiled.map_or(ended.2, |prev| prev.max(ended.2));
                observed_compiled = Some(max_observed);
                compiled = max_observed;
                match land(
                    units,
                    context,
                    &mut flights,
                    &mut compile_overrun,
                    &mut compile_excess,
                    ended,
                ) {
                    Ok(()) => continue,
                    Err(failure) => break Err(failure),
                }
            }
        };
        let held = ending[unit];
        let performing = clock.now();
        let discovered_before = units[unit].discovered();
        // Preserve the original cutoff and terminal obligations even when
        // admitted work waits behind an underestimated piece.
        let performed = units[unit].perform(context, total.saturating_sub(owed[unit]));
        if !discovered_before && units[unit].discovered() {
            needs_refresh = true;
        }
        starved.fill(None);
        alone.fill(false);
        published[unit] = false;
        let ended = clock.now();
        apart += ended.saturating_sub(performing);
        report.admitted.push(Admitted {
            unit,
            stage: work.stage,
            quote: work.quote,
            began,
            formed,
            performed: now,
            actual: ended.saturating_sub(now),
        });
        // The allocator's ending is what follows the last piece performed.
        report.ending = Ending {
            began: ended,
            held,
            ..Ending::default()
        };
        let charged = ended
            .saturating_sub(now)
            .saturating_add(formed.unwrap_or_default());
        if work.stage == Stage::Discovery {
            discovery_effort[unit] += charged;
        } else {
            effort[unit] += charged;
        }
        expected.observe(
            work.stage,
            units[unit].kind(),
            &work.quote,
            ended
                .saturating_sub(now)
                .saturating_add(formed.unwrap_or_default()),
        );
        match performed {
            Ok(observed) => longest = longest.max(observed),
            Err(failure) => break Err(failure),
        }
    };
    if let Some(opened) = opened {
        report.ending.passes += 1;
        report.ending.deciding += clock.now().saturating_sub(opened).saturating_sub(apart);
    }
    // Every unit's record is published as it stands when the work completes
    // normally, while the compiles of the pieces abandoned in flight run.
    // When the work aborted with a failure, skip settling so unsearched units
    // are never persisted into the cache as permanent defaults.
    let settled = if outcome.is_ok() {
        let settling = clock.now();
        let settled = units.iter_mut().try_for_each(|unit| unit.settle(context));
        report.settling += clock.now().saturating_sub(settling);
        settled
    } else {
        Ok(())
    };
    // Everything owed is settled: what the units still hold of their
    // inputs leaves with the optional work.
    for unit in 0..units.len() {
        if units[unit].holding() > 0 {
            give_up_inputs(units, unit, context, clock, &mut own, &mut report);
        }
    }
    // A compile runs to its end: those still running are waited for, and
    // what they formed is dropped.
    let draining = clock.now();
    while flights.iter().any(|flight| flight.formed.is_none()) {
        let (unit, _, took) = workers.wait(None).expect("a compile in flight ends");
        flights
            .iter_mut()
            .find(|flight| flight.unit == unit)
            .expect("a compile that ended was started")
            .formed = Some(took);
    }
    report.ending.draining = clock.now().saturating_sub(draining);
    report.abandoned = flights
        .into_iter()
        .map(|flight| Abandoned {
            unit: flight.unit,
            stage: flight.work.stage,
            quote: flight.work.quote,
            began: flight.began,
            formed: flight.formed.expect("every compile in flight has ended"),
        })
        .collect();
    report.ended = clock.now();
    (report, outcome.and(settled))
}

/// Nothing more of theirs starts: every offer still `standing` is refused
/// for good, for its bytes where it was `starved` or `barred` and otherwise
/// for its seconds. A unit refused for its bytes is told before what it owes is
/// settled: its record states what stopped it.
fn refuse<U: Unit>(
    units: &mut [U],
    context: &mut U::Context,
    standing: Vec<(usize, Work)>,
    starved: &[Option<Starved>],
    barred: &[bool],
) -> Vec<Refused> {
    let refused = standing
        .into_iter()
        .map(|(unit, work)| Refused {
            unit,
            stage: work.stage,
            quote: work.quote,
            footprint: work.footprint,
            refusal: if starved[unit].is_some() || barred[unit] {
                Refusal::Bytes
            } else {
                Refusal::Seconds
            },
            largest: units[unit].largest_footprint(),
            starved: starved[unit],
        })
        .collect::<Vec<_>>();
    for refused in &refused {
        if refused.refusal == Refusal::Bytes {
            units[refused.unit].refused_for_bytes(context);
        }
    }
    refused
}

/// `unit`'s compile ended: the unit holds what it formed, and its piece
/// awaits the device.
/// Minimum priced compile duration that updates the multiplicative
/// `compile_overrun` ratio; shorter priced durations (e.g. 10 ms artifact
/// cache hits) update the additive `compile_excess` instead so OS jitter on a
/// cache hit does not inflate multi-second compiles.
const COMPILE_RATIO_FLOOR: Duration = Duration::from_millis(250);

fn land<U: Unit>(
    units: &mut [U],
    context: &mut U::Context,
    flights: &mut [Flight],
    compile_overrun: &mut f64,
    compile_excess: &mut Duration,
    (unit, formed, took): (usize, U::Formed, Duration),
) -> Result<(), U::Failure> {
    // The compile ended whether or not its unit can hold what it formed.
    let flight = flights
        .iter_mut()
        .find(|flight| flight.unit == unit)
        .expect("a compile that ended was started");
    flight.formed = Some(took);
    if flight.work.forming.unpriced == 0 {
        let priced = flight.work.forming.priced;
        if priced >= COMPILE_RATIO_FLOOR {
            *compile_overrun = compile_overrun.max(took.as_secs_f64() / priced.as_secs_f64());
        } else {
            *compile_excess = (*compile_excess).max(took.saturating_sub(priced));
        }
    }
    units[unit].formed(formed, took, context)
}

/// The load's worker threads ([`seismic::Workers`]): each compile runs on
/// them to its end, with the threads it forms on at once counted against
/// the set's width. No compile has a thread of its own: the set's threads
/// are reused from the first compile of the load to the last.
pub(crate) struct Threads<U: Unit> {
    workers: std::sync::Arc<seismic::Workers>,
    run: fn(U::Forming) -> U::Formed,
    needs: fn(&U::Forming) -> usize,
    /// The threads of each compile in flight, by its unit.
    taken: Vec<(usize, usize)>,
    sender: std::sync::mpsc::Sender<(usize, Result<U::Formed, seismic::threads::Panic>, Duration)>,
    receiver: std::sync::mpsc::Receiver<(usize, Result<U::Formed, seismic::threads::Panic>, Duration)>,
    /// The burst of compiles in flight, from the first started with none
    /// running to the last to end.
    burst: Option<Burst>,
    /// The most the host's room fell in a burst, for each thread it
    /// compiled on at once ([`super::compile_wave_price`],
    /// [`Workers::compile_host`]), and no less than what the load had seen
    /// a thread's compile hold before these workers began.
    compile_host: u64,
    /// Each burst that showed a thread's compile to hold more than it was
    /// priced at: the price it was admitted on and what it held.
    mispriced: Vec<(u64, u64)>,
}

/// A burst of compiles: the host's room when it began
/// ([`super::host_room`]), its least as any of the burst's compiles ended,
/// and the most threads the burst compiled on at once.
struct Burst {
    room: u64,
    lowest: Option<u64>,
    threads: usize,
}

impl<U: Unit> Threads<U> {
    /// Workers that `run` each compile, which forms on `needs` threads at
    /// once, on the threads of `workers`. `compile_host`: what the load
    /// has seen one thread's compile hold so far, nothing if it has seen
    /// none.
    pub fn new(
        workers: std::sync::Arc<seismic::Workers>,
        run: fn(U::Forming) -> U::Formed,
        needs: fn(&U::Forming) -> usize,
        compile_host: u64,
    ) -> Self {
        let (sender, receiver) = std::sync::mpsc::channel();
        Self {
            workers,
            run,
            needs,
            taken: Vec::new(),
            sender,
            receiver,
            burst: None,
            compile_host,
            mispriced: Vec::new(),
        }
    }

    /// The bursts that held more for each thread than a compile was priced
    /// at when they ran: that price, and what a thread held.
    pub fn mispriced(&self) -> &[(u64, u64)] {
        &self.mispriced
    }

    /// A compile ended: its threads are free. A compile that panicked
    /// panics the load here, where its end is read.
    fn joined(
        &mut self,
        (unit, formed, took): (usize, Result<U::Formed, seismic::threads::Panic>, Duration),
    ) -> (usize, U::Formed, Duration) {
        self.taken.retain(|(compiling, _)| *compiling != unit);
        // Each compile's end reads the host's room: the burst's least is
        // what that many threads of compiles held at their most, in this
        // process or a compiler's own (with whatever else took room
        // meanwhile, which only prices a compile higher).
        if let Some(burst) = &mut self.burst {
            let room = super::host_room();
            burst.lowest = Some(burst.lowest.map_or(room, |lowest| lowest.min(room)));
        }
        // The burst is over when its last compile ends. A burst that held
        // more than its compiles were priced at raises the price to what it
        // held, and is kept as a mispricing.
        if self.taken.is_empty() {
            if let Some(burst) = self.burst.take() {
                if let Some(held) = super::compile_wave_price(burst.room, burst.lowest, burst.threads) {
                    if held > self.compile_host {
                        if self.compile_host > 0 {
                            self.mispriced.push((self.compile_host, held));
                        }
                        self.compile_host = held;
                    }
                }
            }
        }
        match formed {
            Ok(formed) => (unit, formed, took),
            Err(panic) => panic.resume(),
        }
    }
}

impl<U: Unit> Workers<U> for Threads<U>
where
    U::Forming: Send + 'static,
    U::Formed: Send + 'static,
{
    fn needs(&self, forming: &U::Forming) -> usize {
        (self.needs)(forming)
    }

    fn free(&self) -> usize {
        self.workers
            .width()
            .saturating_sub(self.taken.iter().map(|(_, threads)| threads).sum())
    }

    fn compile_host(&self) -> u64 {
        self.compile_host
    }

    fn start(&mut self, unit: usize, forming: U::Forming) {
        if self.taken.is_empty() {
            self.burst = Some(Burst {
                room: super::host_room(),
                lowest: None,
                threads: 0,
            });
        }
        self.taken.push((unit, (self.needs)(&forming)));
        if let Some(burst) = &mut self.burst {
            burst.threads = burst
                .threads
                .max(self.taken.iter().map(|(_, threads)| threads).sum());
        }
        let (run, sender) = (self.run, self.sender.clone());
        // A compile's panic ends as one on the allocator would: the
        // allocator resumes it ([`Self::joined`]), so no time is read of it.
        self.workers.spawn(
            move || {
                let began = std::time::Instant::now();
                let formed = run(forming);
                (formed, began.elapsed())
            },
            // The allocator reads every compile it started before it ends.
            move |ended| {
                let (formed, took) = match ended {
                    Ok((formed, took)) => (Ok(formed), took),
                    Err(panic) => (Err(panic), Duration::ZERO),
                };
                let _ = sender.send((unit, formed, took));
            },
        );
    }

    fn ended(&mut self) -> Vec<(usize, U::Formed, Duration)> {
        let ended = self.receiver.try_iter().collect::<Vec<_>>();
        ended.into_iter().map(|ended| self.joined(ended)).collect()
    }

    fn wait(&mut self, within: Option<Duration>) -> Option<(usize, U::Formed, Duration)> {
        use std::sync::mpsc::RecvTimeoutError;
        let ended = match within {
            Some(within) => match self.receiver.recv_timeout(within) {
                Ok(ended) => ended,
                Err(RecvTimeoutError::Timeout) => return None,
                Err(RecvTimeoutError::Disconnected) => {
                    unreachable!("the allocator holds a sender of its own")
                }
            },
            None => self
                .receiver
                .recv()
                .expect("the allocator holds a sender of its own"),
        };
        Some(self.joined(ended))
    }
}
