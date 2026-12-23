//! The interest ledger: the one owner of which experts are wanted, by when,
//! and how surely. Every producer publishes interests (an exact row's
//! request, an ahead row's names, a lookahead router's hints); reads, their
//! priority classes and cancellation, the foresight the ranking keeps
//! experts by, and the calibration of every predicted source are derived
//! from it, by one function each, so no producer has a path of its own.
//!
//! The ledger is owned by `Prefetch`, on the request service's thread under
//! residency, and takes no lock: what other threads learn (a decode launch
//! begun, a step completed or ended, a pass decided, a request closed)
//! reaches it as a [`Told`] through a queue the service drains before it
//! reads the rings ([`Ledger::tell`]). So the decode path's own work, a
//! request's exact interests, never waits on a completion's resolution.
//!
//! An [`Interest`] is `(layer, expert, step, source, rank, lineage)`: the
//! step whose exact rows will route the layer, and the name that wants the
//! expert there. A name carries no probability of its own. The probability
//! a step uses an expert is the one rate the ledger has: measured for the
//! key of every name live for the step when a read's admission is decided
//! ([`Combination`], [`Calibration`], [`Derived`]), so no relation between
//! names is assumed, and an exact row's own request is certain. The ledger
//! holds no read: it is told each expert's read state as it derives it and
//! answers what to do with that read ([`Ledger::act`]).
//!
//! A front row's name is wanted by its request's next pass, not by the next
//! global step: a prompt chunk's launch may run between, and the request
//! may close. Until that pass begins the name is bound to it alone
//! ([`When::Pass`], dated at an estimate); its launch's begin binds it to
//! the launch's step ([`Ledger::tell`], [`Told::Began`]). A request's closing
//! drops every name its rows published ([`Told::Closed`]).
//!
//! An interest lives from its publication until its step's exact rows have
//! routed its layer. As the host sees the route (its request served, or a
//! later ring of the step), the interest is passed ([`Ledger::pass`]): it no
//! longer wants a read, and an unbegun read nothing else wants cancels. Its
//! outcome is resolved once the step completes, from the step's routing
//! record ([`Told::Completed`]): whether the exact rows chose the expert,
//! the one count every predicted source's precision is measured by. A step
//! that ends without completing drops its interests unresolved, and the
//! names its rows published with them: a pass that never completed guessed
//! nothing ([`Told::Ended`]). A pass's guesses are judged once its round is
//! decided ([`Told::Decided`]): each guessed row's standing counts into
//! [`Stands`], and the interests its request's rows beyond the first wrong
//! guess named fall: they want no read, so their reads cancel where
//! unbegun; a fallen name stays with its step's other names until the step
//! resolves, so the combination they are calibrated by counts the guesses
//! that fell as it counts those that stood.
//!
//! A step's resolution at each layer also forms its counterfactual demand
//! cohort, once ([`Cohort`]): every expert the step read there that missed,
//! or hit a record a hint's read ahead landed for it, each such saved read
//! with the hint leads whose names would have landed it in time
//! ([`Catchers`]). The hint gate prices each lead by the stall only it
//! saves (`watcher::gate`).
//!
//! Every read short of due is ranked by the step that wants it, the
//! soonest first, then by its `p`, the likeliest first
//! ([`Ledger::schedule`]): the order its link reads them in
//! (`seismic_io::Want`). The drive starts a read
//! ahead whenever no parked read is queued and the bytes in flight leave
//! it room under the knee (`seismic_io`, "Order and depth"), so the drive
//! time the parked reads leave goes to the named reads in that order: a
//! right read saves its step's park only if it lands before that step
//! reaches its layer, which the soonest wanted is the nearest to missing.
//! Which names are read at all is the price's alone (`Admit`). A front
//! row's names are ranked so too: the exact row that uses one is its
//! request's pass of its depth, the step it is dated by.
//!
//! Every rate here rolls on one turnover's epochs (`horizon::Window`): a
//! combination's on its group's tier-0 turnover, a stand rate on the
//! bank-wide one. Each reads its bound, 1, before its first count, and
//! never returns to it.
//!
//! A read cancels only if no piece of it has begun: cancelling the unstarted
//! pieces of a begun read fails the whole expert after its begun bytes were
//! read, wasting them.
//!
//! Each read ahead the executor issues is attributed to the interest that
//! led its expert's aggregate as it was issued ([`Ledger::issued`]), until
//! its bytes' fate is known ([`Spent`]): an exact row of a later step uses
//! the expert (it chooses it, served by the landed read, or requests it
//! while the read is in flight); the read is cancelled before any piece
//! began; or an exact row requests the expert again with no read in flight,
//! the landed bytes evicted unused. A read whose leading interest drops
//! unresolved with an ahead row's lineage (a wrong guess's verdict, its
//! request's closing, its pass never completing) is a fallen guess's. The
//! resolution, verdict and expiry that end interests are the one producer
//! of these fates, so what the reads ahead were worth is measured by the
//! same path that calibrates the precision they were priced by.
//!
//! Every pass with rows ahead awaits its verdict from its launch's begin
//! ([`Told::Began`], a grouped launch's as a decode launch's), by its
//! step: a verdict names the step of the pass it judges
//! ([`Told::Decided`]), and nothing is matched by order. A pass ends
//! awaiting once: by its verdict; by its discard, its outputs unused (a
//! queued pass orphaned, an aborted outcome, [`Told::Discarded`]), which
//! drops the names it published as a pass that never completed does; by
//! its launch ending uncompleted; or by its request's closing. A verdict or
//! discard of a pass that awaits none is a broken invariant. The verdict
//! judges the pass's front row's guess ([`Judged`]), which the front rows'
//! record counts by kind (`watcher::telemetry::FrontSkips`); a discard or
//! closing leaves it unjudged. So every front row of a completed pass is
//! judged once. A verify pass's acceptable rows are judged by its own
//! verdict, each up to the first that fell ([`Accepted`]), which the same
//! record counts by depth: the stand rates a verify pass is priced by.
//!
//! A front row runs on a guess one of two predictors made behind its
//! request's pass before ([`GuessKind`]): the front row's selection of a
//! pass whose chain held up to it, or the MTP head's selection one past the
//! chained ones. The ring that names a front row's experts is the one
//! authority of its guess's kind ([`Ledger::row`]), and its step's routing
//! records of its pass's ([`Told::Completed`]); the kind is judged for the
//! front rows' record (`watcher::telemetry::FrontSkips`), and prices
//! nothing: a stand rate is keyed by depth and form alone ([`Stands`]).

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::num::NonZeroU8;
use std::ops::AddAssign;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use super::horizon::{self, RegimeAged, RegimeEpoch, Time, Tokens, Window};
use super::watcher::{At, DecodeRow, Step};
use crate::operation::{GuessKind, RequestId, TokenId};

/// The kind of the guess step row `row` ran on, of its step's `guesses`
/// (STEP_GUESSES, as its rings and routing records carry it): none of a row
/// that is no front row, or of an idle front row, which the chain did not
/// reach and which runs on its pass's pending token (`crate::Rows::Front`):
/// its pass's front rows of a guess lead its idle ones.
fn ran_on(guesses: u32, row: usize) -> Option<GuessKind> {
    GuessKind::of_word(perchcore_kernels::guess_kind(guesses as i32, row))
}

/// The kinds of a pass's front rows' guesses by depth ([`GuessKind`]):
/// its step's STEP_GUESSES fields re-based to its first front row, so field
/// `d` is the guess of depth `d + 1`'s (0 none: a pass of no front rows has
/// none): what its rows' judgments report ([`Judged::kind`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::experts) struct Kinds(u32);

impl Kinds {
    /// The kinds of the front rows from batch row `first` on, of a step's
    /// `guesses` word (STEP_GUESSES): none past the first that ran on no
    /// guess ([`ran_on`]).
    fn of(guesses: u32, first: usize) -> Self {
        let rows = perchcore_kernels::constants::VERIFY_ROWS as usize;
        let kinds = (first..rows).map_while(|row| ran_on(guesses, row));
        Self(kinds.enumerate().fold(0, |word, (depth, kind)| word | (kind.word() as u32) << (STEP_GUESS_BITS * depth)))
    }

    /// The kind of the guess of 0-based depth `depth`, none past the pass's
    /// front rows.
    pub fn at(self, depth: usize) -> Option<GuessKind> {
        let field = (self.0 >> (STEP_GUESS_BITS * depth)) & ((1 << STEP_GUESS_BITS) - 1);
        GuessKind::of_word(field as i32)
    }
}

/// A kind's field width (streaming_words.seismic's STEP_GUESS_BITS).
const STEP_GUESS_BITS: usize = perchcore_kernels::constants::STEP_GUESS_BITS as usize;

/// An ahead row of a pass: its index among the pass's ahead rows (0 the
/// first after its exact rows), and, of a row that only runs ahead (a front
/// row), the kind of the guess it runs on (its ring's RING_GUESSES field);
/// none of a row whose acceptance may extend the commit (a verification's
/// proposal).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(in crate::experts) struct Row {
    pub index: u8,
    pub front: Option<GuessKind>,
}

impl Row {
    /// Whether its acceptance may extend the commit.
    pub fn acceptable(self) -> bool {
        self.front.is_none()
    }
}

/// Who wants an expert. Sources are the pass's rows and token routing
/// history, never its kind: an exact row's request, an ahead row's route, or
/// token-conditioned routing foresight.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(in crate::experts) enum Source {
    /// An exact row's own request (or a step that waits on a read in
    /// flight): certain, and wanted now.
    Exact,
    /// An ahead row's route, which the exact row of the pass its token is
    /// exact in routes again where every guess before it stands.
    Ahead(Row),
    /// Token-conditioned cross-burst routing foresight derived from the
    /// upcoming burst's exact/drafted tokens (`Told::DraftTokens` / `Told::Began`)
    /// via live per-token and bigram routing history (`TokenRoutes`).
    Token,
    /// Cross-pass intra-token foresight: an earlier visit of the same physical
    /// expert stack within the same step routed this expert, predicting reuse
    /// at a subsequent visit of that physical stack in the same step.
    CrossPass,
}

impl Source {
    /// The ahead row it is of, if any.
    pub fn row(self) -> Option<Row> {
        match self {
            Self::Exact | Self::Token | Self::CrossPass => None,
            Self::Ahead(row) => Some(row),
        }
    }

    /// The depth of the row it is of: 0 of an exact row's, `j` of a pass's
    /// `j`th ahead row's.
    pub fn depth(self) -> u8 {
        self.row().map_or(0, |row| row.index + 1)
    }

    /// Whether it is of a verify row: an acceptable row's route or hint.
    pub fn verifies(self) -> bool {
        self.row().is_some_and(Row::acceptable)
    }
}

/// A predicted name apart from the pass that published it: its source and
/// the rank of the choice that named the expert. What a combination key is
/// formed of ([`Combination::of`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(in crate::experts) struct Kind {
    pub source: Source,
    pub rank: u8,
}

/// The pass row a name derives from, where it is an ahead row: its pass's
/// request; its batch row in its pass's launch; and the guessed rows up to
/// it (`steps::AheadOf::guessed`), by which a verdict on the pass drops the
/// names of rows beyond its first wrong guess.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::experts) struct Lineage {
    pub request: RequestId,
    pub row: usize,
    pub guessed: NonZeroU8,
}

/// The step a name is for: a step begun, or its request's `pass`-th decode
/// pass, not yet begun, dated meanwhile at `estimate` (the step it would be
/// were every launch until then the request's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::experts) enum When {
    Step(Step),
    Pass { request: RequestId, pass: u64, estimate: Step },
}

impl When {
    /// The step it is bound to, or its estimate while awaiting a pass.
    pub(in crate::experts) fn step(self) -> Step {
        match self {
            Self::Step(step) | Self::Pass { estimate: step, .. } => step,
        }
    }

    /// Whether it is bound to a step begun, which resolves and expires it.
    fn bound(self) -> bool {
        matches!(self, Self::Step(_))
    }
}

/// How a ring's entry of one batch row names its experts ([`Ledger::row`]):
/// as an exact row of its own step, or as an ahead row, for the step its
/// token is exact in, of its lineage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::experts) enum Origin {
    Exact,
    Ahead { row: Row, when: When, lineage: Lineage },
}

/// A producer's name of one expert, as it publishes it ([`Ledger::publish`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::experts) struct Name {
    pub source: Source,
    /// The step whose exact rows route the layer and would use the expert.
    pub when: When,
    /// The rank of the choice that named it (0 a row's best).
    pub rank: u8,
    /// The route that published it, in the device's order.
    pub from: At,
    /// Whether the expert was absent as it was named (nothing held, kept or
    /// landed it): only such a name's outcome measures what reading ahead
    /// on its source's names is worth.
    pub candidate: bool,
    /// The ahead row it derives from, none of an exact row's name.
    pub lineage: Option<Lineage>,
}

/// One producer's want of one expert.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::experts) struct Interest {
    pub source: Source,
    /// The step that wants it: bound, or an estimated future pass.
    pub when: When,
    pub rank: u8,
    pub from: At,
    pub candidate: bool,
    pub lineage: Option<Lineage>,
    /// When its producer first named it (a republication keeps it): the
    /// earliest a read on its name could have been issued.
    named: Instant,
    /// When its step's route was seen past its layer: it wants no read any
    /// more, and waits for its outcome. The time its step read the expert
    /// there, as the host saw it.
    passed: Option<Instant>,
    /// Its guess fell: it wants no read, and waits for its step's outcome
    /// beside the names that stood ([`Calibration`]'s combinations).
    fell: bool,
    /// When it was published, among every interest: equals order as their
    /// producers named them (a ring's best first).
    order: u64,
}

impl Interest {
    /// The step that wants it: bound, or its estimate while awaiting a pass.
    pub(in crate::experts) fn step(&self) -> Step {
        self.when.step()
    }

    /// The predicted name it is; none for an exact request.
    fn kind(&self) -> Option<Kind> {
        match self.source {
            Source::Exact => None,
            source => Some(Kind { source, rank: self.rank }),
        }
    }

    /// Whether it is for a step begun, which resolves and expires it.
    fn bound(&self) -> bool {
        self.when.bound()
    }

    /// The nearest of names first ([`Look`]'s order, then the best rank):
    /// the name computed closest to the use leads an expert's read.
    fn nearness(&self) -> (Look, u8) {
        (Look::of(self.source), self.rank)
    }

    /// Whether `other` is the same producer's want: one source of one
    /// request (an ahead row's names of two requests are two wants), for one
    /// step or pass.
    fn same(&self, other: &Interest) -> bool {
        self.source == other.source
            && self.lineage.map(|lineage| lineage.request) == other.lineage.map(|lineage| lineage.request)
            && match (self.when, other.when) {
                (When::Step(left), When::Step(right)) => left == right,
                (When::Pass { request: lr, pass: lp, .. }, When::Pass { request: rr, pass: rp, .. }) => (lr, lp) == (rr, rp),
                _ => false,
            }
    }
}

/// Where an expert's read stands, as the executor tells the ledger.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::experts) enum Read {
    /// Nothing holds, reads or lands it.
    Absent,
    /// Its read ahead is queued or running; `begun` once any piece has been
    /// taken by a worker.
    Reading { begun: bool },
    /// Read, or read by its own request, landing into its record.
    Landing,
    /// In the bank or the tier.
    Held,
}

/// An expert's live interests together.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::experts) struct Derived {
    /// The earliest step any live interest wants it at: its read's
    /// deadline.
    pub step: Step,
    /// The probability it is used then: its names' combination's measured
    /// rate ([`Calibration`]).
    pub p: f64,
}

/// What a read of an expert is ordered as, derived from its [`Derived`]
/// (`Ledger::act`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::experts) enum Class {
    /// Certain and wanted now: a step parks on it.
    Due,
    /// Wanted from the estimated start of `step` at its layer, used with
    /// probability `p`: ranked by `step`, the soonest first, then by `p`
    /// ([`Ledger::schedule`]).
    Expected { step: Step, p: f64 },
}

/// What to do with an expert's read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::experts) enum Act {
    /// Nothing to change.
    Keep,
    /// Start a read ordered as `Class`.
    Issue(Class),
    /// Order its queued read as `Class`.
    Reprice(Class),
    /// Cancel its queued read: nothing wants it any more and no piece has
    /// begun.
    Cancel,
}

/// An expert's act in [`Ledger::schedule`]'s order: of a read short of
/// due, the likeliest live interest wanting it by its class's step, which
/// leads the read it issues ([`Ledger::issued`]), and the first publication
/// among them, which orders reads otherwise alike.
#[derive(Clone, Copy, Debug)]
pub(in crate::experts) struct Scheduled {
    pub layer: usize,
    pub expert: usize,
    pub act: Act,
    pub leading: Option<Interest>,
    first: u64,
}

/// How an executor admits a read ahead: whether an aggregate probability
/// `p` of use reaches the break-even of a read of its expert's bytes,
/// whatever source named it (a calibrated `p` is all that tells sources
/// apart; the break-even is the cost model's, `perchcore_cost_model::ReadAdmission`).
/// Asked only of a read short of due, so a due read is never priced.
pub(in crate::experts) trait Admit {
    fn admits(&self, p: f64) -> bool;
}

/// An expert a completed step's exact rows chose at a layer: whether a read
/// ahead of it saved a miss (`saves`, the telemetry's), and whether it was
/// served from the tier (where a read ahead lands).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::experts) struct Chosen {
    pub expert: usize,
    pub saves: bool,
    pub tier: bool,
}

/// One predicted interest's outcome once its step completed: whether its
/// exact rows chose the expert there (`routed`), and so whether a read
/// ahead of it saved one (`used`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::experts) struct Resolved {
    pub source: Source,
    pub layer: usize,
    pub expert: usize,
    pub candidate: bool,
    pub routed: bool,
    pub used: bool,
    /// Used, and served from the tier: its read landed before the route.
    pub early: bool,
}

/// What a step's completion resolved ([`Ledger::tell`]): its predicted
/// interests' outcomes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in crate::experts) struct Learned {
    pub resolved: Vec<Resolved>,
}

/// The kind of name a read ahead was issued for: the source of the
/// interest that led its expert's aggregate ([`Ledger::issued`]). A front
/// row's route (`Source::Ahead`) or token-conditioned routing foresight
/// (`Source::Token`); an exact request issues no read ahead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::experts) enum Basis {
    Front,
    Token,
}

impl Basis {
    /// Every basis, in [`Self::index`] order.
    pub const ALL: [Basis; 2] = [Basis::Front, Basis::Token];

    pub fn of(source: Source) -> Self {
        match source {
            Source::Ahead(_) => Self::Front,
            Source::Token | Source::CrossPass => Self::Token,
            Source::Exact => panic!("no read ahead is an exact request's"),
        }
    }

    pub fn index(self) -> usize {
        self as usize
    }
}

/// What became of a read ahead's bytes ([`Ledger::issued`]), by the
/// [`Basis`] it was issued for and whether its name's guess fell (its
/// leading interest dropped unresolved with an ahead row's lineage); of a
/// read cancelled or used, the depth of the row whose name led it and
/// whether that row was a verify row (`verify`, [`Source::verifies`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::experts) enum Spent {
    /// Its leading name's guess fell: wanted by no step now, though an
    /// exact row may still use it.
    Fell { basis: Basis, bytes: u64 },
    /// Cancelled before any piece began: none of its bytes were read.
    Cancelled { basis: Basis, depth: u8, verify: bool, fell: bool, bytes: u64 },
    /// An exact row used its expert: chose it, served by the landed read,
    /// or requested it while the read was in flight.
    Used { basis: Basis, depth: u8, verify: bool, fell: bool, bytes: u64 },
    /// Settled without being used: its target step resolved without choosing
    /// it, it was replaced by a newer read of the same expert, or it was
    /// evicted/failed before demand arrived. Never emitted while the read is
    /// still pending for a future step.
    Unused { basis: Basis, depth: u8, verify: bool, fell: bool, bytes: u64 },
}

/// The target of an issued read ahead: bound to a step begun, or awaiting
/// a request's future decode pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IssuedTarget {
    Bound(Step),
    Pass(RequestId, u64),
}

/// A read ahead issued and not yet spent ([`Ledger::issued`]): what it was
/// issued for, the depth of the row whose name led it ([`Source::depth`]),
/// the publication order of the interest that led it (unique, kept across a
/// republication), its bytes, and whether that interest's guess fell; the
/// step it was admitted for (its leading interest's), its target step or
/// future pass ([`IssuedTarget`]), when it was issued,
/// and when it landed ([`Ledger::landed`]): its landing's measured
/// duration, by which a resolution finds who would have caught it.
#[derive(Clone, Copy, Debug)]
struct Issued {
    basis: Basis,
    depth: u8,
    verify: bool,
    led: u64,
    bytes: u64,
    fell: bool,
    step: Step,
    target: IssuedTarget,
    issued: Instant,
    landed: Option<Instant>,
}

/// What a decision learned of a pass's guesses (`crate::AheadVerdict`):
/// of each acceptable row, in row order, whether it stood (its token the
/// selection of the row before it); the tokens its front rows ran on, by
/// depth; and the sequence's true tokens the decision learned, at the
/// positions after its pass's exact row in order (its exact row's
/// selection, then each accepted proposal's). A front row of depth `d` is
/// judged by the decision that learns its position's truth: its own pass's
/// at depth 1, a decision `d − 1` passes later past it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in crate::experts) struct Verdict {
    pub acceptable: Vec<bool>,
    pub front: Vec<TokenId>,
    pub truths: Vec<TokenId>,
}

/// A front row's guess as a verdict judged it ([`Ledger::take_judged`]):
/// the step whose launch ran the row, its batch row, its depth (1 its
/// pass's first front row), its guess's kind (its step's routing records'
/// RING_GUESSES), and whether the guess stood; none where no verdict judged
/// it (its pass was discarded or its request closed first, a guess before
/// it fell, or no decision learned its position's truth).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::experts) struct Judged {
    pub step: Step,
    pub row: usize,
    pub depth: u8,
    pub kind: GuessKind,
    pub stood: Option<bool>,
}

/// An acceptable row's guess as its own pass's verdict judged it
/// ([`Ledger::take_judged`]): its depth (1 its pass's first acceptable row)
/// and whether it stood, every acceptable row before it having stood.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::experts) struct Accepted {
    pub depth: u8,
    pub stood: bool,
}

/// A completed pass's guessed front rows awaiting their judgments
/// ([`Fronted::Rows`]): the batch row of its first (depth 1), their kinds
/// by depth, how many it ran on a guess (its idle rows past them name
/// nothing and are never judged), the depths judged and found standing so
/// far, and, once its own verdict came, the tokens they ran on.
#[derive(Clone, Debug, PartialEq, Eq)]
struct FrontPass {
    first: usize,
    kinds: Kinds,
    rows: u8,
    stood: u8,
    tokens: Option<Vec<TokenId>>,
}

impl FrontPass {
    /// Its front row of depth `depth`'s judgment as no verdict decided it.
    fn unjudged(&self, step: Step, depth: u8) -> Judged {
        let kind = self.kinds.at(usize::from(depth) - 1).expect("a front pass's row has its kind");
        Judged { step, row: self.first + usize::from(depth) - 1, depth, kind, stood: None }
    }

    /// Its rows not yet judged, as no verdict decides them.
    fn pending(&self, step: Step) -> impl Iterator<Item = Judged> + '_ {
        (self.stood + 1..=self.rows).map(move |depth| self.unjudged(step, depth))
    }
}

/// A pass with rows ahead awaiting its verdict, by its front rows: none (a
/// pass of acceptable rows); a launch yet to complete (its first front
/// row's batch row and how many it runs, idle ones included); its guessed
/// front rows awaiting their judgments ([`FrontPass`]); or front rows of no
/// guess's kind, as their kinds gave none (`ran_on`) or no routing record
/// carried them (its every streamed layer whole, so none was written): its
/// verdict counts into no stand rate and judges nothing, as nothing is
/// measured of a kind, but its first front token's fall drops the names
/// its rows published all the same.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Fronted {
    Without,
    Running { first: usize, rows: u8 },
    Rows(FrontPass),
    Unread,
}

/// A pass awaiting its verdict and, past it, its deeper front rows'
/// judgments: its exact row's position (the truths its decision learns are
/// of the positions after it), whether its own verdict came, and its rows
/// ahead ([`Fronted`]).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Awaiting {
    exact: u64,
    acceptable: usize,
    decided: bool,
    fronted: Fronted,
}

/// A launch begun ([`Told::Began`]).
#[derive(Debug)]
pub(in crate::experts) enum Launched {
    /// A decode launch's batch rows (`ExpertStep::decoding`), by which its
    /// rings' rows name, and the `padding` rows its class runs past them.
    Decode { rows: Box<[DecodeRow]>, padding: usize },
    /// A grouped launch's requests whose passes run rows ahead
    /// (`ExpertStep::guessing`): its rows name nothing ahead (its rings'
    /// rows are exact), and its passes await their verdicts.
    Grouped(Box<[RequestId]>),
}

/// What another thread tells the ledger, drained in order on its own
/// ([`Ledger::tell`]).
#[derive(Debug)]
pub(in crate::experts) enum Told {
    /// A launch of step `step` begins, a decode launch or a grouped one
    /// with rows ahead ([`Launched`]): sent before it is queued, so before
    /// any ring of it is written.
    Began { step: Step, launch: Launched },
    /// Step `step` completed, its exact rows choosing at each layer the
    /// experts `chose` lists (ascending), its front rows running on guesses
    /// of the kinds `guesses` holds (STEP_GUESSES, as its routing records
    /// carry it; none where every streamed layer was whole and wrote none),
    /// per-layer `(row, expert)` pairs (`row_experts`) for live token routing
    /// learning (`TokenRoutes`), actual physical `physical_rows` dispatched
    /// (including front rows), and per-layer post-site `(gpu_host_misses,
    /// cpu_sited)` counts (`layer_misses`).
    Completed {
        step: Step,
        chose: Vec<Vec<Chosen>>,
        guesses: Option<u32>,
        row_experts: Vec<Vec<(u8, u16)>>,
        physical_rows: u64,
        layer_misses: Vec<(u64, u64)>,
    },
    /// Step `step` ended, `completed` (it ran on the device, whatever its
    /// outputs) or not: sent once the steps know it ended, so no ring of it
    /// is read as live after it is drained.
    Ended { step: Step, completed: bool },
    /// Request `request`'s pass of step `step` was decided: its guesses
    /// and the truths it learned are `verdict`'s (none where the decision
    /// judged none and learned no truth past its exact row).
    Decided { step: Step, request: RequestId, verdict: Verdict },
    /// Request `request`'s pass of step `step` was discarded: it completed,
    /// but its outputs are no sequence's, so no verdict will judge it.
    Discarded { step: Step, request: RequestId },
    /// Request `request` closed: none of its passes will come.
    Closed(RequestId),
    /// Commit an ephemeral transactional working request `from` into its
    /// caller request `into`, merging per-request pass counts and token route
    /// history before retiring `from` (without firing request-close telemetry).
    MergeRequest { from: RequestId, into: RequestId },
    /// An MTP head draft launched after a verify step completed: the drive is
    /// idle for `estimated_seconds` until the next verify step begins
    /// (`Told::Began`).
    DraftWindow { estimated_seconds: f64 },
    /// Exact/drafted tokens for `request`'s upcoming burst (anchor `y_0` on
    /// head launch, then drafted proposals `[y_1..y_k]` on head completion):
    /// publishes token-conditioned `Source::Token` interests for the next pass.
    DraftTokens { request: RequestId, tokens: Vec<TokenId> },
    /// Per-row prompt routes exported from a completed grouped prefill chain
    /// (`SplitValues::crossing.routes`), seeding `TokenRoutes` unigrams,
    /// bigrams, and per-request span history before decode step 1.
    PromptRoutes {
        tokens: Box<[TokenId]>,
        row_requests: Box<[Option<RequestId>]>,
        layer_routes: Vec<Vec<u16>>,
        selected: usize,
    },
}

/// Outcomes counted, and how many of them hit (a name's expert chosen, a
/// guess standing).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::experts) struct Tally {
    counted: u64,
    hit: u64,
}

impl Tally {
    fn of(hit: bool) -> Self {
        Self { counted: 1, hit: u64::from(hit) }
    }

    /// The share that hit; none of no outcome.
    pub fn rate(self) -> Option<f64> {
        (self.counted > 0).then(|| self.hit as f64 / self.counted as f64)
    }

    /// The rate over a window's two tallies, as [`horizon::Window::read`]
    /// gives them: a window read holds an outcome.
    fn over((previous, current): (&Tally, &Tally)) -> f64 {
        let mut tally = *previous;
        tally += *current;
        tally.rate().expect("a window read holds an outcome")
    }
}

impl horizon::Tally for Tally {
    fn is_empty(&self) -> bool {
        self.counted == 0
    }
}

impl AddAssign for Tally {
    fn add_assign(&mut self, other: Self) {
        self.counted += other.counted;
        self.hit += other.hit;
    }
}

/// The form of a pass's guessed rows (§3.3): front rows, or verify rows.
/// A plain pass guesses none.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(in crate::experts) enum Form {
    Front,
    Verify,
}

impl Form {
    /// The form of rows that verify where `verifies`, else front.
    pub fn of(verifies: bool) -> Self {
        if verifies { Self::Verify } else { Self::Front }
    }
}

/// What a look saw (§3.5): its row's route, token-conditioned routing
/// history, or an earlier cross-pass visit of the same physical stack in the
/// same step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(in crate::experts) enum Seen {
    Route,
    Token,
    CrossPass,
}

/// One source of names (§3.5): what it saw, at the depth of the row it came
/// from (0 an exact row), in the row's form. Ordered nearest first: by
/// (depth, what it saw), the look computed closest to the use first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(in crate::experts) struct Look {
    pub depth: u8,
    pub seen: Seen,
    pub form: Form,
}

/// Distinct `Seen` values: `Route`, `Token`, and `CrossPass`.
const SEEN_KINDS: usize = 3;

/// The looks' domain: 3 × DEPTHS × 2.
pub(in crate::experts) const LOOKS: usize = SEEN_KINDS * super::DEPTHS * 2;

impl Look {
    /// The look `source` names by.
    pub fn of(source: Source) -> Self {
        let seen = match source {
            Source::Ahead(_) | Source::Exact => Seen::Route,
            Source::Token => Seen::Token,
            Source::CrossPass => Seen::CrossPass,
        };
        Self { depth: source.depth(), seen, form: Form::of(source.verifies()) }
    }

    /// Its index in 0..LOOKS. Panics where its depth is outside the domain:
    /// no row names past it.
    fn index(self) -> usize {
        let depth = usize::from(self.depth);
        assert!(depth < super::DEPTHS, "a look of depth {depth} past the decode form's {} rows", super::DEPTHS);
        let seen = match self.seen {
            Seen::Route => 0,
            Seen::Token => 1,
            Seen::CrossPass => 2,
        };
        (depth * SEEN_KINDS + seen) * 2 + self.form as usize
    }
}

/// The ledger's combination key (§3.5), bounded by construction: the
/// nearest look that named the expert for the step, the best rank that look
/// named it at, and the number of distinct looks that named it (their
/// agreement, with no relation between them assumed). Two requests' names
/// from one look are one look. Domain LOOKS × k × LOOKS.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(in crate::experts) struct Combination {
    pub nearest: Look,
    pub rank: u8,
    pub looks: u8,
}

impl Combination {
    /// The combination of the predicted names `kinds`; none of none.
    fn of(kinds: impl IntoIterator<Item = Kind>) -> Option<Self> {
        let kinds = kinds.into_iter().map(|kind| (Look::of(kind.source), kind.rank)).collect::<Vec<_>>();
        let nearest = kinds.iter().map(|&(look, _)| look).min()?;
        let rank = kinds.iter().filter(|&&(look, _)| look == nearest).map(|&(_, rank)| rank).min()?;
        let mut looks = kinds.iter().map(|&(look, _)| look).collect::<Vec<_>>();
        looks.sort_unstable();
        looks.dedup();
        let looks = u8::try_from(looks.len()).expect("at most LOOKS looks");
        Some(Self { nearest, rank, looks })
    }

    /// Its cell in a table of `ranks` ranks. Panics where its rank is not
    /// below `ranks` or its look count is outside `1..=LOOKS`.
    fn index(self, ranks: usize) -> usize {
        let rank = usize::from(self.rank);
        assert!(rank < ranks, "a name at rank {rank} of a ring naming {ranks} a row");
        let looks = usize::from(self.looks);
        assert!((1..=LOOKS).contains(&looks), "a combination of {looks} looks outside 1..={LOOKS}");
        (self.nearest.index() * ranks + rank) * LOOKS + looks - 1
    }
}

/// The names ledger's combination rates (§3.5), one dense table per bank
/// group: for each key ([`Combination`]), the share of the experts a read's
/// admission was decided on with that key for one step that the step used,
/// over a window on the group's tier-0 epochs. It is the one probability of
/// use the ledger has: no relation between names is assumed, and nothing is
/// composed from a name's own rate. An unmeasured key reads its bound, 1: a
/// key never seen is admitted, so its outcome measures it, and a window
/// once counted never reads unmeasured again, so each key is tried at most
/// once. Memory LOOKS × k × LOOKS windows a group, whatever the run.
#[derive(Debug)]
pub(in crate::experts) struct Calibration {
    ranks: usize,
    groups: Vec<Vec<Window<Tally>>>,
}

impl Calibration {
    /// None counted, for groups at `epochs` (each group's tier-0 epoch now),
    /// of rings naming `ranks` experts a row.
    fn new(epochs: impl ExactSizeIterator<Item = u64>, ranks: usize) -> Self {
        let cells = LOOKS * ranks * LOOKS;
        Self { ranks, groups: epochs.map(|epoch| vec![Window::new(epoch); cells]).collect() }
    }

    /// Bytes held by these dense combination tables (constant in run length
    /// and τ; charged against the load).
    pub fn bytes(&self) -> u64 {
        Self::bytes_for(self.groups.len(), self.ranks)
    }

    /// Bytes a dense combination table of `groups` groups and `ranks` ranks
    /// holds.
    pub fn bytes_for(groups: usize, ranks: usize) -> u64 {
        (groups * LOOKS * ranks * LOOKS * std::mem::size_of::<Window<Tally>>()) as u64
    }

    /// The measured probability an expert `combination` named for a step of
    /// `group` is used there, at the group's `epoch`: its bound, 1, before
    /// any outcome.
    fn combined(&mut self, group: usize, combination: Combination, epoch: u64) -> f64 {
        self.groups[group][combination.index(self.ranks)].read(epoch).map_or(1., Tally::over)
    }

    /// An expert `combination` named for a step of `group` was `used` there.
    fn count(&mut self, group: usize, combination: Combination, epoch: u64, used: bool) {
        *self.groups[group][combination.index(self.ranks)].count(epoch) += Tally::of(used);
    }
}

/// Exponential-backoff multiplier cap (`2^3 = 8x` bank turnover) for a silent
/// stand-rate row whose re-entry probes keep falling, bounding worst-case
/// probe overhead below `1 / 8` of a bank turnover.
const STAND_STALE_MAX_FACTOR: f64 = 8.0;

/// Derive the base staleness window (in tokens) for silent stand-rate rows
/// from the bank's live turnover horizon (`tau_0` on tier 0): uses `tau_0`
/// directly when finite, or falls back to `bank_epoch` / `32.0` before the
/// first bank turnover is measured.
fn stand_stale_base(times: &horizon::Times) -> f64 {
    match times.horizon(0, horizon::Tier::COMPUTE, horizon::Reader::Observe) {
        Some(horizon::Horizon::Tokens(tau)) if tau.get().is_finite() && tau.get() >= 1.0 => {
            tau.get()
        }
        _ => 32.0,
    }
}

/// A stand rate's state (§3.3): unjudged (its bound 1), or judged over a
/// regime-scoped aged window on the bank-wide epochs, which holds its last
/// measurement, with its age, while its row is not run within the same
/// physical [`RegimeEpoch`]. Any physical tier/residency regime transition
/// makes prior-regime judgements inapplicable by construction, while within a
/// regime [`Stands::live_rate`] expires silent rows past `stale_after` tokens
/// so a transient hard passage cannot permanently trap decode at a narrow width.
pub(in crate::experts) enum Judgement {
    Unjudged,
    Judged {
        window: RegimeAged<Tally>,
        stale_after: f64,
    },
}

/// The guessed rows a pass runs: 1..DEPTHS − 1, past its exact row.
const ROWS: usize = super::DEPTHS - 1;

/// The one owner of how often a pass's guessed rows stand (§3.3), by depth
/// and form: of each, row `j` standing, every row before it having stood,
/// counted as the verdicts judge them: a verify row's by its own pass's,
/// a front row of depth `j` by the decision that learns its token's truth,
/// `j − 1` passes after its own ([`Ledger::tell`], [`Told::Decided`]). A
/// front row's guess's kind is not part of the key: no reader prices names
/// by lineage.
///
/// The interest ledger counts it; the ranking and its shadows
/// ([`Self::through_rows`]) and the regime ([`Self::rate`]) read it, through
/// one shared handle. Each rate rolls on the bank-wide turnover's epochs
/// (`horizon::Times::bank_epoch`): a verdict prices every group's reads.
/// A row unjudged reads its bound, 1, until its first verdict; a row the
/// run stops computing keeps its last rate, with its age, and never
/// returns to its bound. Memory 2·(DEPTHS − 1) windows.
#[derive(Clone)]
pub(in crate::experts) struct Stands {
    time: Time,
    rows: Arc<Mutex<[[Judgement; 2]; ROWS]>>,
}

impl std::fmt::Debug for Stands {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("Stands").finish_non_exhaustive()
    }
}

impl Stands {
    /// None judged, rolling on `time`'s bank-wide epochs.
    pub(crate) fn new(time: Time) -> Self {
        let rows = std::array::from_fn(|_| [Judgement::Unjudged, Judgement::Unjudged]);
        Self { time, rows: Arc::new(Mutex::new(rows)) }
    }

    /// Locks the stand rates, then reads the physical regime epoch, bank-wide
    /// epoch, and clock under that lock so every count and read observes
    /// monotonically non-decreasing `(regime, epoch, now)`. `horizon::Time` is
    /// a leaf lock, so `Stands::rows -> horizon::Time` cannot deadlock.
    fn lock_with_now(&self) -> (MutexGuard<'_, [[Judgement; 2]; ROWS]>, RegimeEpoch, u64, Tokens, f64) {
        let rows = self.rows.lock().expect("the stand rates");
        let times = self.time.lock();
        let (regime, epoch, now, stale_base) = (
            times.regime_epoch(),
            times.bank_epoch(),
            times.clock.through_latest(),
            stand_stale_base(&times),
        );
        drop(times);
        (rows, regime, epoch, now, stale_base)
    }

    /// Row `row`'s cell. Panics where `row` is not a guessed row,
    /// 1..DEPTHS − 1: row 0 is the exact row, which always stands.
    fn cell(rows: &mut [[Judgement; 2]; ROWS], row: usize, form: Form) -> &mut Judgement {
        assert!((1..=ROWS).contains(&row), "row {row} is no guessed row of 1..={ROWS}");
        &mut rows[row - 1][form as usize]
    }

    /// Row `row` of `form`, every row before it having stood, `stood` or
    /// fell, judged now.
    pub(super) fn count(&self, row: usize, form: Form, stood: bool) {
        let (mut rows, regime, epoch, now, stale_base) = self.lock_with_now();
        let stale_max = stale_base * STAND_STALE_MAX_FACTOR;
        let cell = Self::cell(&mut rows, row, form);
        match cell {
            Judgement::Unjudged => {
                *cell = Judgement::Judged {
                    window: RegimeAged::new(regime, epoch),
                    stale_after: stale_base,
                };
            }
            Judgement::Judged { window, stale_after } => {
                match window.read(regime, epoch, now) {
                    None => {
                        // Regime transitioned: reset backoff to base; `window.count`
                        // below starts fresh at `regime`.
                        *stale_after = stale_base;
                    }
                    Some((_, age)) if age.get() >= *stale_after => {
                        // Re-entering after staleness expiry within the same regime:
                        // drop the frozen pre-silence epoch tally so the fresh probe
                        // stands on its own verdict, and back off exponentially if it
                        // still falls (or reset to base if it stands).
                        window.reset(regime, epoch);
                        *stale_after = if stood {
                            stale_base
                        } else {
                            (*stale_after * 2.0).clamp(stale_base, stale_max)
                        };
                    }
                    Some(_) if stood => {
                        *stale_after = stale_base;
                    }
                    Some(_) => {}
                }
            }
        }
        let Judgement::Judged { window, .. } = cell else { unreachable!("judged above") };
        *window.count(regime, epoch, now) += Tally::of(stood);
    }

    /// r_row of `form` (§3.4) and its age, the tokens since its row was last
    /// judged in the current physical regime: row `row` ≥ 1 standing, every
    /// row before it having stood; none unjudged in this regime (whose bound,
    /// 1, the caller applies).
    pub fn judged(&self, row: usize, form: Form) -> Option<(f64, Tokens)> {
        let (mut rows, regime, epoch, now, _) = self.lock_with_now();
        Self::read(&mut rows, row, form, regime, epoch, now)
    }

    /// r_row of `form`: [`Self::judged`]'s rate.
    pub fn rate(&self, row: usize, form: Form) -> Option<f64> {
        self.judged(row, form).map(|(rate, _)| rate)
    }

    /// The token-age staleness threshold currently governing `(row, form)`
    /// (`stale_base`..=`8 * stale_base`) in the current physical regime.
    pub fn stale_after(&self, row: usize, form: Form) -> f64 {
        let (mut rows, regime, _, _, stale_base) = self.lock_with_now();
        match Self::cell(&mut rows, row, form) {
            Judgement::Unjudged => stale_base,
            Judgement::Judged { window, stale_after } if window.regime() == regime => *stale_after,
            Judgement::Judged { .. } => stale_base,
        }
    }

    /// r_row for `preferred`, falling back to the other form's live rate when
    /// `preferred` is stale relative to it (strictly older on the token clock
    /// and the other form is still fresh), and expiring to `None` once silent
    /// for at least `stale_after` tokens so `Regime::verify_emitted` carries
    /// forward the shallower live stand rate instead of staying permanently
    /// trapped by a frozen warmup or hard-passage sample. An unjudged
    /// `preferred` row (or one from a prior physical regime) stays `None` (its
    /// optimistic bound 1).
    pub fn live_rate(&self, row: usize, preferred: Form) -> Option<f64> {
        let (mut rows, regime, epoch, now, _) = self.lock_with_now();
        let (rate, age, stale_after) = Self::read_with_stale(&mut rows, row, preferred, regime, epoch, now)?;
        let other = match preferred {
            Form::Front => Form::Verify,
            Form::Verify => Form::Front,
        };
        if let Some((other_rate, other_age, other_stale_after)) =
            Self::read_with_stale(&mut rows, row, other, regime, epoch, now)
        {
            if other_age.get() < other_stale_after && other_age < age {
                return Some(other_rate);
            }
        }
        if age.get() >= stale_after {
            return None;
        }
        Some(rate)
    }

    /// Conditional front-row stand rates `r_1..r_{DEPTHS-1}`, unjudged rows at
    /// their bound 1.0 (design §3.3), read under a single lock of the clock
    /// and stand table.
    pub fn front_rates(&self) -> [f64; ROWS] {
        let (mut rows, regime, epoch, now, _) = self.lock_with_now();
        std::array::from_fn(|index| Self::read(&mut rows, index + 1, Form::Front, regime, epoch, now).map_or(1.0, |(rate, _)| rate))
    }

    /// σ_depth of `form` (§3.3): the probability a pass's first `depth`
    /// guessed rows all stand, Π_{row ≤ depth} r_row, an unjudged row's at
    /// its bound 1.
    pub fn through_rows(&self, depth: usize, form: Form) -> f64 {
        let (mut rows, regime, epoch, now, _) = self.lock_with_now();
        (1..=depth).map(|row| Self::read(&mut rows, row, form, regime, epoch, now).map_or(1., |(rate, _)| rate)).product()
    }

    fn read_with_stale(
        rows: &mut [[Judgement; 2]; ROWS],
        row: usize,
        form: Form,
        regime: RegimeEpoch,
        epoch: u64,
        now: Tokens,
    ) -> Option<(f64, Tokens, f64)> {
        match Self::cell(rows, row, form) {
            Judgement::Unjudged => None,
            Judgement::Judged { window, stale_after } => {
                let (tallies, age) = window.read(regime, epoch, now)?;
                Some((Tally::over(tallies), age, *stale_after))
            }
        }
    }

    fn read(
        rows: &mut [[Judgement; 2]; ROWS],
        row: usize,
        form: Form,
        regime: RegimeEpoch,
        epoch: u64,
        now: Tokens,
    ) -> Option<(f64, Tokens)> {
        Self::read_with_stale(rows, row, form, regime, epoch, now).map(|(rate, age, _)| (rate, age))
    }
}

#[derive(Debug, Default)]
struct Entry {
    interests: Vec<Interest>,
    /// Each step a read's admission was decided for, and the combination
    /// it was decided on, once each: what the step's outcome counts against
    /// ([`Calibration`]).
    decided: Vec<(Step, Combination)>,
}

impl Entry {
    /// Its interests that want a read: neither passed nor fallen.
    fn live(&self) -> impl Iterator<Item = &Interest> + Clone {
        self.interests.iter().filter(|interest| interest.passed.is_none() && !interest.fell)
    }

    /// Its earliest live interest's step, and the probability it is used
    /// there ([`Self::chance`]), at its group's `epoch`.
    fn derived(&self, calibration: &mut Calibration, group: usize, epoch: u64) -> Option<Derived> {
        let step = self.live().map(Interest::step).min()?;
        Some(Derived { step, p: self.chance(step, calibration, group, epoch) })
    }

    /// Whether an exact request makes this expert due at `now`: a step
    /// parks on it, unpriced.
    fn is_due(&self, now: Step) -> bool {
        self.live().any(|interest| interest.source == Source::Exact && interest.step() <= now)
    }

    /// The combination of the predicted interests for `step`, live,
    /// passed or fallen ([`Combination`]): what its use there is
    /// calibrated by; none where an exact row requests it there, which is
    /// certain, or none predicts it.
    fn named(&self, step: Step) -> Option<Combination> {
        if self.at(step).any(|interest| interest.source == Source::Exact) {
            return None;
        }
        Combination::of(self.interests.iter().filter(|interest| interest.step() == step).filter_map(Interest::kind))
    }

    /// The probability it is used at `step`: certain where an exact row
    /// requests it there, else its predicted names' combination's measured
    /// rate in `group` at `epoch`.
    fn chance(&self, step: Step, calibration: &mut Calibration, group: usize, epoch: u64) -> f64 {
        self.named(step).map_or(1., |combination| calibration.combined(group, combination, epoch))
    }

    /// Note that a read's admission for `step` was decided on its names
    /// there, once each combination.
    fn decide(&mut self, step: Step) {
        if let Some(combination) = self.named(step) {
            if !self.decided.iter().any(|(at, decided)| *at == step && *decided == combination) {
                self.decided.push((step, combination));
            }
        }
    }

    /// The earliest step a live interest wants it at whose use there is
    /// admitted by `admit`, and that probability ([`Self::chance`]): an
    /// early lookahead hint below the break-even never shadows an admitted
    /// ahead-row interest for the next step, nor pulls its deadline ahead
    /// of genuine earlier-step reads. Each step is visited in ascending
    /// order: an expert holds a few interests, so each visit is a pass over
    /// them. Each step visited is a decision on its names ([`Self::decide`]).
    fn admitted_class(&mut self, admit: &impl Admit, calibration: &mut Calibration, group: usize, epoch: u64) -> Option<Class> {
        let mut step = self.live().map(Interest::step).min()?;
        loop {
            self.decide(step);
            let p = self.chance(step, calibration, group, epoch);
            if admit.admits(p) {
                return Some(Class::Expected { step, p });
            }
            step = self.live().map(Interest::step).filter(|&later| later > step).min()?;
        }
    }

    /// The live interests wanting it at `step`.
    fn at(&self, step: Step) -> impl Iterator<Item = &Interest> + Clone {
        self.live().filter(move |interest| interest.step() == step)
    }

    /// The live interest that leads its read at `step`: the nearest name
    /// ([`Interest::nearness`]).
    fn leading(&self, step: Step) -> Option<&Interest> {
        self.at(step).min_by_key(|interest| interest.nearness())
    }
}

/// A decode launch begun: each batch row, the padding rows its class runs
/// past them, and each request's pass index in it.
#[derive(Debug)]
struct Launch {
    rows: Box<[DecodeRow]>,
    padding: usize,
    passes: Vec<(RequestId, u64)>,
}

impl Launch {
    fn pass(&self, request: RequestId) -> u64 {
        self.passes.iter().find(|&&(of, _)| of == request).map(|&(_, pass)| pass).expect("a launch's row's request has its pass")
    }
}

/// Every layer's experts' interests, every predicted source's calibration,
/// and the decode launches and passes the names are bound by.
pub(in crate::experts) struct Ledger {
    layers: Vec<BTreeMap<usize, Entry>>,
    /// Each layer's bank group, whose tier-0 epochs its combination rates
    /// roll on.
    groups: Vec<usize>,
    calibration: Calibration,
    stands: Stands,
    time: Time,
    /// The latest route the host has seen (step and layer): where a step
    /// is due from and an expected read's time is counted from.
    reached: (Step, usize),
    /// Per layer, the latest step whose route there the host has seen done
    /// (its request out): a ring its route published after it, or one of
    /// the next layer's routes ([`Self::route_seen`]).
    routed: Vec<Step>,
    /// The interests published so far ([`Interest::order`]).
    published: u64,
    /// The decode launches begun and not ended, by step.
    launches: BTreeMap<Step, Launch>,
    /// Each open request's decode passes begun.
    passes: HashMap<RequestId, u64>,
    /// The experts whose aggregate changed off their read's derivation (a
    /// told event), owed one ([`Self::take_owed`]).
    owed: BTreeSet<(usize, usize)>,
    /// The reads ahead issued whose bytes' fate is not yet known, by
    /// `(layer, expert)`: at most one landing per expert, so a later read of
    /// one replaces its earlier, whose landed bytes went unused.
    reads: HashMap<(usize, usize), Issued>,
    /// Path 0 (`LinkMover`) opportunistic DMA staging copies that landed
    /// (`Self::link_landed`), keyed by `(step, layer, expert)` until
    /// `Self::resolve` clears the step.
    landed_links: BTreeSet<(Step, usize, usize)>,
    /// The fates learned since last taken ([`Self::take_spent`]).
    spent: Vec<Spent>,
    /// Each open request's passes with rows ahead awaiting their verdicts,
    /// and past them their deeper front rows' judgments, by step: an open
    /// request that ran one keeps its map until it closes, so a discard of
    /// a closed request's pass is told apart.
    awaiting: HashMap<RequestId, BTreeMap<Step, Awaiting>>,
    /// The front rows' guesses judged since last taken, and the acceptable
    /// rows' ([`Self::take_judged`]).
    judged: Vec<Judged>,
    accepted: Vec<Accepted>,
    /// Active MTP head draft window (`(started, estimated_seconds)`): set on
    /// [`Told::DraftWindow`] and cleared on [`Told::Began`].
    draft_window: Option<(Instant, f64)>,
    /// Number of calibrated ranks per look (`RANKS`).
    ranks: usize,
    /// Bounded live per-token and bigram routing table (`Source::Token`).
    token_routes: TokenRoutes,
    /// Completed verify steps waiting for their per-request verdict before
    /// feeding committed rows into `token_routes` (rejected/discarded rows
    /// never train `TokenRoutes`).
    pending_token_routes: BTreeMap<Step, PendingTokenRoutes>,
    /// Drafted/anchor tokens buffered for each request's upcoming pass
    /// (`Told::DraftTokens`), cleared once that pass begins or closes.
    pending_draft_tokens: HashMap<RequestId, Vec<TokenId>>,
    /// High-confidence `Source::Token` predictions (`p >= 0.70`) from the most
    /// recent `Told::DraftTokens` or `Told::Began` publication, forwarded to
    /// `Directory` to protect upcoming drafted tokens' residents from eviction.
    token_protected: Vec<((usize, usize), Step, f64)>,
    /// Online cross-layer co-activation table `P(e_{L+1} | e_L)` trained from
    /// prompt and decode per-row routes, queried when layer `L` parks to
    /// predict layer `L+1`'s absent experts during inter-layer drive slack.
    coactivation: Coactivation,
}

const COACT_SLOTS: usize = 16;
const COACT_DECAY_AT: u16 = 512;

/// Fixed-slot inline top-16 next-layer co-activation counts for one `(layer, e_L)`.
#[derive(Clone, Copy, Debug)]
struct CoactEntry {
    seen: u16,
    len: u8,
    targets: [(u16, u16); COACT_SLOTS],
}

impl Default for CoactEntry {
    fn default() -> Self {
        Self { seen: 0, len: 0, targets: [(0, 0); COACT_SLOTS] }
    }
}

impl CoactEntry {
    fn observe(&mut self, dst_experts: &[u16]) {
        if self.seen >= COACT_DECAY_AT {
            self.seen /= 2;
            let mut write = 0usize;
            for read in 0..usize::from(self.len) {
                let (e, c) = self.targets[read];
                let halved = c / 2;
                if halved > 0 {
                    self.targets[write] = (e, halved);
                    write += 1;
                }
            }
            self.len = write as u8;
        }
        self.seen = self.seen.saturating_add(1);
        for &dst in dst_experts {
            let len = usize::from(self.len);
            if let Some(slot) = self.targets[..len].iter_mut().find(|&&mut (e, _)| e == dst) {
                slot.1 = slot.1.saturating_add(1);
            } else if len < COACT_SLOTS {
                self.targets[len] = (dst, 1);
                self.len += 1;
            } else if let Some((min_idx, &(_, min_c))) = self.targets.iter().enumerate().min_by_key(|&(_, &(_, c))| c) {
                if min_c <= 1 {
                    self.targets[min_idx] = (dst, 1);
                }
            }
        }
    }
}

/// Bounded online cross-layer co-activation predictor `P(e_{L+1} | e_L)`.
#[derive(Clone, Debug, Default)]
struct Coactivation {
    /// `transitions[l][e1]` tracks top-16 co-activated experts in layer `l + 1`.
    transitions: Vec<Vec<CoactEntry>>,
}

impl Coactivation {
    fn new(layers: usize) -> Self {
        Self { transitions: vec![Vec::new(); layers.saturating_sub(1)] }
    }

    fn observe_pair(&mut self, layer: usize, src_experts: &[u16], dst_experts: &[u16]) {
        if layer >= self.transitions.len() || src_experts.is_empty() || dst_experts.is_empty() {
            return;
        }
        let table = &mut self.transitions[layer];
        for &src in src_experts {
            let idx = usize::from(src);
            if table.len() <= idx {
                table.resize(idx + 1, CoactEntry::default());
            }
            table[idx].observe(dst_experts);
        }
    }

    fn observe_prompt_range(&mut self, layer_routes: &[Vec<u16>], selected: usize, range: std::ops::Range<usize>) {
        if selected == 0 || layer_routes.len() < 2 || range.is_empty() {
            return;
        }
        let pairs = (layer_routes.len() - 1).min(self.transitions.len());
        for l in 0..pairs {
            let rows = (layer_routes[l].len() / selected).min(layer_routes[l + 1].len() / selected);
            let end = range.end.min(rows);
            for r in range.start..end {
                let start = r * selected;
                let end = start + selected;
                self.observe_pair(l, &layer_routes[l][start..end], &layer_routes[l + 1][start..end]);
            }
        }
    }

    fn observe_decode(&mut self, row_experts: &[Vec<(u8, u16)>]) {
        if row_experts.len() < 2 {
            return;
        }
        let pairs = (row_experts.len() - 1).min(self.transitions.len());
        let mut src_buf = Vec::with_capacity(16);
        let mut dst_buf = Vec::with_capacity(16);
        for l in 0..pairs {
            let src = &row_experts[l];
            let dst = &row_experts[l + 1];
            if src.is_empty() || dst.is_empty() {
                continue;
            }
            let max_row = src
                .iter()
                .chain(dst.iter())
                .map(|&(r, _)| r)
                .max()
                .unwrap_or(0);
            for row in 0..=max_row {
                src_buf.clear();
                dst_buf.clear();
                for &(r, e) in src {
                    if r == row {
                        src_buf.push(e);
                    }
                }
                for &(r, e) in dst {
                    if r == row {
                        dst_buf.push(e);
                    }
                }
                if !src_buf.is_empty() && !dst_buf.is_empty() {
                    self.observe_pair(l, &src_buf, &dst_buf);
                }
            }
        }
    }

    /// Predict absent experts of `layer + 1` from `layer`'s live per-row routed
    /// experts via per-row max then multi-row noisy-OR, filtered by `include`.
    fn predict_next_layer(
        &self,
        layer: usize,
        routed_rows: &[&[u16]],
        mut include: impl FnMut(usize) -> bool,
    ) -> Vec<(usize, f64)> {
        let Some(table) = self.transitions.get(layer) else {
            return Vec::new();
        };
        if table.is_empty() || routed_rows.is_empty() {
            return Vec::new();
        }
        let mut p_not: HashMap<u16, f64> = HashMap::new();
        let mut row_max: HashMap<u16, f64> = HashMap::new();
        for &row in routed_rows {
            row_max.clear();
            for &e1 in row {
                let Some(entry) = table.get(usize::from(e1)) else {
                    continue;
                };
                if entry.seen < 2 {
                    continue;
                }
                let denom = f64::from(entry.seen) + 2.0;
                for &(e2, c12) in &entry.targets[..usize::from(entry.len)] {
                    if c12 == 0 {
                        continue;
                    }
                    let p = f64::from(c12) / denom;
                    let slot = row_max.entry(e2).or_insert(0.0);
                    if p > *slot {
                        *slot = p;
                    }
                }
            }
            for (&e2, &p) in &row_max {
                if include(usize::from(e2)) {
                    let q = p_not.entry(e2).or_insert(1.0);
                    *q *= 1.0 - p;
                }
            }
        }
        let mut out: Vec<(usize, f64)> = p_not
            .into_iter()
            .filter_map(|(e2, q)| {
                let p = (1.0 - q).clamp(0.0, 1.0);
                (p > 0.0).then_some((usize::from(e2), p))
            })
            .collect();
        out.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out
    }
}

struct PendingTokenRoutes {
    rows: Box<[DecodeRow]>,
    row_experts: Vec<Vec<(u8, u16)>>,
    remaining: Vec<RequestId>,
}

/// Bounded per-layer expert hit counts for one unigram token or bigram pair.
#[derive(Clone, Debug, Default)]
struct TokenLayerStats {
    seen: u16,
    hits: Vec<(u16, u16)>,
}

impl TokenLayerStats {
    /// Halve counters before `u16` saturation (at `u16::MAX / 2` or the
    /// caller's turnover-derived `decay_at`) and track up to `max_experts`
    /// distinct experts (`>= 2 * experts.len()`, scaling with `top_k`).
    fn observe(&mut self, experts: &[u16], max_experts: usize, decay_at: u16) {
        let cap = max_experts.max(experts.len().saturating_mul(2)).max(1);
        let limit = decay_at.max(1);
        if self.seen >= limit {
            self.seen /= 2;
            for &mut (_, ref mut count) in &mut self.hits {
                *count /= 2;
            }
            self.hits.retain(|&(_, count)| count > 0);
        }
        self.seen = self.seen.saturating_add(1);
        for &expert in experts {
            if let Some(entry) = self.hits.iter_mut().find(|&&mut (e, _)| e == expert) {
                entry.1 = entry.1.saturating_add(1);
            } else if self.hits.len() < cap {
                self.hits.push((expert, 1));
            } else if let Some((idx, _)) = self.hits.iter().enumerate().min_by_key(|&(_, &(_, c))| c) {
                if self.hits[idx].1 <= 1 {
                    self.hits[idx] = (expert, 1);
                }
            }
        }
    }

    /// Laplace-smoothed probability `hits / (seen + 1)` for each tracked expert
    /// once the token/bigram has been observed at least once.
    fn probs(&self) -> impl Iterator<Item = (usize, f64)> + '_ {
        let ready = self.seen >= 1;
        let denom = f64::from(self.seen) + 1.0;
        self.hits
            .iter()
            .filter(move |_| ready)
            .map(move |&(expert, count)| (usize::from(expert), f64::from(count) / denom))
    }
}

/// Compact flat per-layer routed expert IDs for one committed token in
/// [`RequestRouteHistory`] (one contiguous buffer per token instead of `L`
/// per-layer `Vec` allocations).
#[derive(Clone)]
struct TokenLayerExperts {
    experts: Box<[u16]>,
    offsets: Box<[u16]>,
}

impl TokenLayerExperts {
    fn from_layers(per_layer: &[Vec<u16>]) -> Self {
        let total: usize = per_layer.iter().map(Vec::len).sum();
        let mut experts = Vec::with_capacity(total);
        let mut offsets = Vec::with_capacity(per_layer.len() + 1);
        offsets.push(0);
        for layer in per_layer {
            experts.extend_from_slice(layer);
            offsets.push(u16::try_from(experts.len()).unwrap_or(u16::MAX));
        }
        Self {
            experts: experts.into_boxed_slice(),
            offsets: offsets.into_boxed_slice(),
        }
    }

    fn from_prompt_row(layers: usize, layer_routes: &[Vec<u16>], row_idx: usize, selected: usize) -> Self {
        let mut experts = Vec::with_capacity(layers.saturating_mul(selected));
        let mut offsets = Vec::with_capacity(layers + 1);
        offsets.push(0);
        let start = row_idx.saturating_mul(selected);
        let end = start.saturating_add(selected);
        for layer in 0..layers {
            if let Some(routes) = layer_routes.get(layer) {
                if end <= routes.len() {
                    experts.extend(routes[start..end].iter().copied().filter(|&e| e != u16::MAX));
                }
            }
            offsets.push(u16::try_from(experts.len()).unwrap_or(u16::MAX));
        }
        Self {
            experts: experts.into_boxed_slice(),
            offsets: offsets.into_boxed_slice(),
        }
    }

    fn layer(&self, layer: usize) -> &[u16] {
        let Some(&start) = self.offsets.get(layer) else {
            return &[];
        };
        let Some(&end) = self.offsets.get(layer + 1) else {
            return &[];
        };
        let (s, e) = (usize::from(start), usize::from(end));
        if s <= e && e <= self.experts.len() {
            &self.experts[s..e]
        } else {
            &[]
        }
    }
}

/// Bounded per-request committed token + per-layer expert route history used
/// for exact span matching (`expert-streaming.md` §6: when the output re-emits
/// a span of earlier tokens, the recorded routes predict the upcoming layers'
/// experts with high precision, calibrated like any other `Source::Token`).
#[derive(Default)]
struct RequestRouteHistory {
    /// True first `(token, experts)` ever pushed for this request, retained
    /// even when bounded `tokens`/`experts` evict older entries (so merging an
    /// ephemeral transactional request always learns the exact boundary bigram
    /// `(caller.last_token, tx.first_token)` even at `max_history_tokens == 1`).
    first: Option<(TokenId, TokenLayerExperts)>,
    tokens: VecDeque<TokenId>,
    /// `experts[pos].layer(layer)` holds the expert IDs routed for `tokens[pos]` at `layer`.
    experts: VecDeque<TokenLayerExperts>,
}

impl RequestRouteHistory {
    fn push(&mut self, token: TokenId, per_layer: TokenLayerExperts, max_tokens: usize) {
        if self.first.is_none() {
            self.first = Some((token, per_layer.clone()));
        }
        let cap = max_tokens.max(1);
        while self.tokens.len() >= cap {
            self.tokens.pop_front();
            self.experts.pop_front();
        }
        self.tokens.push_back(token);
        self.experts.push_back(per_layer);
    }

    fn last_token(&self) -> Option<TokenId> {
        self.tokens.back().copied()
    }

    /// Find the most recent position `p` in `self.tokens` where the trailing
    /// 2-token suffix `(prev, cur)` (preferring a 3-token suffix `(prev2, prev, cur)`
    /// when `prev2` is present) matches. Returns `(pos, matched_len)`.
    fn match_suffix(&self, prev2: Option<TokenId>, prev: TokenId, cur: TokenId) -> Option<(usize, usize)> {
        let len = self.tokens.len();
        if len < 2 {
            return None;
        }
        if let Some(p2) = prev2 {
            if len >= 3 {
                for p in (2..len).rev() {
                    if self.tokens[p] == cur && self.tokens[p - 1] == prev && self.tokens[p - 2] == p2 {
                        return Some((p, 3));
                    }
                }
            }
        }
        for p in (1..len).rev() {
            if self.tokens[p] == cur && self.tokens[p - 1] == prev {
                return Some((p, 2));
            }
        }
        None
    }
}

/// Bounded live per-token, bigram, and per-request span routing table owned by
/// `Ledger` (`Source::Token`): learns `(token, layer) -> experts`,
/// `((prev, token), layer) -> experts`, and per-request committed route spans
/// from completed decode/verify passes, and predicts burst-level union
/// probabilities `1 - Π_j (1 - p(e | y_j))` plus exact span matches for
/// upcoming drafted tokens (`Told::DraftTokens` / `Told::Began`).
struct TokenRoutes {
    layers: usize,
    max_experts: usize,
    decay_at: u16,
    max_unigrams: usize,
    max_bigrams: usize,
    max_history_tokens: usize,
    unigrams: HashMap<TokenId, Vec<TokenLayerStats>>,
    unigram_order: VecDeque<TokenId>,
    bigrams: HashMap<(TokenId, TokenId), Vec<TokenLayerStats>>,
    bigram_order: VecDeque<(TokenId, TokenId)>,
    per_request: HashMap<RequestId, RequestRouteHistory>,
}

impl TokenRoutes {
    /// Default host memory budget (16 MiB) for the token/bigram/span routing
    /// tables, divided cleanly by actual `(layers, top_k)` entry byte cost so
    /// shallow and deep models alike stay strictly within budget.
    const DEFAULT_BUDGET_BYTES: usize = 16 * 1024 * 1024;

    fn new(layers: usize) -> Self {
        Self::with_budget(layers, 8, Self::DEFAULT_BUDGET_BYTES)
    }

    fn with_budget(layers: usize, top_k: usize, budget_bytes: usize) -> Self {
        let layers_n = layers.max(1);
        let k = top_k.max(1);
        let max_experts = k.saturating_mul(2);
        // Per-entry byte cost for one unigram/bigram across all layers:
        // `layers * (size_of::<TokenLayerStats>() + max_experts * size_of::<(u16, u16)>())`.
        let stats_entry_bytes = layers_n
            * (std::mem::size_of::<TokenLayerStats>()
                + max_experts * std::mem::size_of::<(u16, u16)>());
        let history_token_bytes = layers_n
            * (std::mem::size_of::<Vec<u16>>() + k * std::mem::size_of::<u16>());
        // Allocate 40% to unigrams, 40% to bigrams, 20% to per-request span history.
        let max_unigrams = ((budget_bytes * 2 / 5) / stats_entry_bytes.max(1)).max(1);
        let max_bigrams = ((budget_bytes * 2 / 5) / stats_entry_bytes.max(1)).max(1);
        let max_history_tokens = ((budget_bytes / 5) / history_token_bytes.max(1)).max(1);
        let decay_at = (max_history_tokens.min(u16::MAX as usize / 2) as u16).max(1);
        Self {
            layers,
            max_experts,
            decay_at,
            max_unigrams,
            max_bigrams,
            max_history_tokens,
            unigrams: HashMap::new(),
            unigram_order: VecDeque::new(),
            bigrams: HashMap::new(),
            bigram_order: VecDeque::new(),
            per_request: HashMap::new(),
        }
    }

    fn remove_request(&mut self, request: RequestId) {
        self.per_request.remove(&request);
    }

    fn merge_request(&mut self, from: RequestId, into: RequestId) {
        if from == into {
            return;
        }
        let Some(mut src) = self.per_request.remove(&from) else {
            return;
        };
        let max_history_tokens = self.max_history_tokens;
        let max_experts = self.max_experts;
        let decay_at = self.decay_at;
        let prev = self.per_request.get(&into).and_then(RequestRouteHistory::last_token);
        if let (Some(prev_tok), Some((first_tok, first_experts))) = (prev, src.first.as_ref()) {
            for layer in 0..self.layers {
                let experts = first_experts.layer(layer);
                if !experts.is_empty() {
                    self.bigram_mut((prev_tok, *first_tok))[layer].observe(
                        experts,
                        max_experts,
                        decay_at,
                    );
                }
            }
        }
        let dst = self.per_request.entry(into).or_default();
        if dst.first.is_none() {
            dst.first = src.first;
        }
        while let (Some(tok), Some(exp)) = (src.tokens.pop_front(), src.experts.pop_front()) {
            dst.push(tok, exp, max_history_tokens);
        }
    }

    fn unigram_mut(&mut self, token: TokenId) -> &mut Vec<TokenLayerStats> {
        if !self.unigrams.contains_key(&token) {
            if self.unigrams.len() >= self.max_unigrams {
                if let Some(oldest) = self.unigram_order.pop_front() {
                    self.unigrams.remove(&oldest);
                }
            }
            self.unigram_order.push_back(token);
            self.unigrams.insert(token, vec![TokenLayerStats::default(); self.layers]);
        }
        self.unigrams.get_mut(&token).expect("inserted above")
    }

    fn bigram_mut(&mut self, pair: (TokenId, TokenId)) -> &mut Vec<TokenLayerStats> {
        if !self.bigrams.contains_key(&pair) {
            if self.bigrams.len() >= self.max_bigrams {
                if let Some(oldest) = self.bigram_order.pop_front() {
                    self.bigrams.remove(&oldest);
                }
            }
            self.bigram_order.push_back(pair);
            self.bigrams.insert(pair, vec![TokenLayerStats::default(); self.layers]);
        }
        self.bigrams.get_mut(&pair).expect("inserted above")
    }

    /// Learn per-row routing from a completed decode/verify step, including
    /// only rows for which `include(row)` holds (so rejected draft rows and
    /// unverified front rows never train `TokenRoutes`).
    fn observe_where(&mut self, rows: &[DecodeRow], row_experts: &[Vec<(u8, u16)>], include: impl Fn(&DecodeRow) -> bool) {
        if self.layers == 0 || row_experts.is_empty() {
            return;
        }
        let mut per_row: Vec<Vec<Vec<u16>>> = vec![vec![Vec::new(); self.layers]; rows.len()];
        for (layer, pairs) in row_experts.iter().enumerate().take(self.layers) {
            for &(row, expert) in pairs {
                if let Some(layers_for_row) = per_row.get_mut(usize::from(row)) {
                    layers_for_row[layer].push(expert);
                }
            }
        }
        for (row_idx, row) in rows.iter().enumerate() {
            if !include(row) {
                continue;
            }
            let Some(token) = row.token else {
                continue;
            };
            let row_layers = std::mem::take(&mut per_row[row_idx]);
            if !row_layers.iter().any(|e| !e.is_empty()) {
                continue;
            }
            let prev = self.per_request.get(&row.request).and_then(RequestRouteHistory::last_token);
            let max_experts = self.max_experts;
            let decay_at = self.decay_at;
            let max_history_tokens = self.max_history_tokens;
            let uni = self.unigram_mut(token);
            for (layer, experts) in row_layers.iter().enumerate() {
                if !experts.is_empty() {
                    uni[layer].observe(experts, max_experts, decay_at);
                }
            }
            if let Some(prev_tok) = prev {
                let bi = self.bigram_mut((prev_tok, token));
                for (layer, experts) in row_layers.iter().enumerate() {
                    if !experts.is_empty() {
                        bi[layer].observe(experts, max_experts, decay_at);
                    }
                }
            }
            self.per_request
                .entry(row.request)
                .or_default()
                .push(token, TokenLayerExperts::from_layers(&row_layers), max_history_tokens);
        }
    }

    fn observe_prompt_range(
        &mut self,
        tokens: &[TokenId],
        row_requests: &[Option<RequestId>],
        layer_routes: &[Vec<u16>],
        selected: usize,
        range: std::ops::Range<usize>,
        closed_requests: &std::collections::HashSet<RequestId>,
    ) {
        if self.layers == 0 || tokens.is_empty() || selected == 0 || layer_routes.is_empty() || range.is_empty() {
            return;
        }
        let max_experts = self.max_experts.max(selected.saturating_mul(2));
        let decay_at = self.decay_at;
        let expected_len = tokens.len().saturating_mul(selected);
        let row_end = range.end.min(tokens.len());
        let active_layers = self.layers.min(layer_routes.len());
        for row_idx in range.start..row_end {
            let token = tokens[row_idx];
            let start = row_idx * selected;
            let end = start + selected;
            {
                let uni = self.unigram_mut(token);
                for (layer, routes) in layer_routes.iter().enumerate().take(active_layers) {
                    if routes.len() >= expected_len {
                        uni[layer].observe(&routes[start..end], max_experts, decay_at);
                    }
                }
            }
            // Immutable request-boundary check: adjacent rows form a bigram only
            // when `row_requests` is empty (single anonymous stream) or both rows
            // carry the exact same `Some(RequestId)`. Adjacent `None` rows never
            // merge across a missing or distinct request boundary.
            let same_req = row_idx > 0
                && (row_requests.is_empty()
                    || matches!(
                        (
                            row_requests.get(row_idx).copied().flatten(),
                            row_requests.get(row_idx - 1).copied().flatten(),
                        ),
                        (Some(cur), Some(prev)) if cur == prev
                    ));
            if same_req {
                let bi = self.bigram_mut((tokens[row_idx - 1], token));
                for (layer, routes) in layer_routes.iter().enumerate().take(active_layers) {
                    if routes.len() >= expected_len {
                        bi[layer].observe(&routes[start..end], max_experts, decay_at);
                    }
                }
            }
        }
        if !row_requests.is_empty() {
            let max_history_tokens = self.max_history_tokens.max(1);
            let hist_start = range.start.max(tokens.len().saturating_sub(max_history_tokens));
            for row_idx in hist_start..row_end {
                let Some(req) = row_requests.get(row_idx).copied().flatten() else {
                    continue;
                };
                if closed_requests.contains(&req) {
                    continue;
                }
                let entry = TokenLayerExperts::from_prompt_row(self.layers, layer_routes, row_idx, selected);
                self.per_request
                    .entry(req)
                    .or_default()
                    .push(tokens[row_idx], entry, max_history_tokens);
            }
        }
    }

    /// Predict `(layer, expert, confidence_bucket, p_union)` for an upcoming
    /// burst of `tokens` for `request`, combining:
    /// 1. Exact per-request span matching against committed route history
    ///    (rank 0 for matched positions, rank 1 for 3-gram continuation), and
    /// 2. Noisy-OR union probability across bigram (using `request`'s trailing
    ///    committed token for `tokens[0]`) and unigram stats (`seen >= 1`,
    ///    preferring `seen >= 2` before falling back to `seen >= 1`).
    /// Buckets: `0` for `p >= 0.85` / exact span match, `1` for `0.70..0.85`,
    /// `2` for `0.55..0.70`, `3` for `0.25..0.55` (admitted only when
    /// `PathAdmission::break_even` allows free-slack reads).
    fn predict(&self, request: Option<RequestId>, tokens: &[TokenId]) -> Vec<(usize, usize, u8, f64)> {
        if self.layers == 0 || tokens.is_empty() {
            return Vec::new();
        }
        let hist = request.and_then(|r| self.per_request.get(&r));
        let mut span_matches: Vec<(usize, u8)> = Vec::new();
        if let Some(hist) = hist {
            let hlen = hist.tokens.len();
            if hlen >= 1 {
                let mut ctx: Vec<TokenId> = Vec::with_capacity(2 + tokens.len());
                if hlen >= 2 {
                    ctx.push(hist.tokens[hlen - 2]);
                }
                ctx.push(hist.tokens[hlen - 1]);
                let prefix_len = ctx.len();
                ctx.extend_from_slice(tokens);
                for q_idx in 0..tokens.len() {
                    let c_idx = prefix_len + q_idx;
                    let prev = ctx[c_idx - 1];
                    let prev2 = (c_idx >= 2).then(|| ctx[c_idx - 2]);
                    if let Some((pos, matched_len)) = hist.match_suffix(prev2, prev, ctx[c_idx]) {
                        span_matches.push((pos, 0));
                        // When a 3-token span matches at the end of the current
                        // drafted prefix (e.g. anchor arrival at DraftWindow start),
                        // predict the next token in the matched span at bucket 1.
                        if q_idx + 1 == tokens.len() && matched_len >= 3 && pos + 1 < hlen {
                            span_matches.push((pos + 1, 1));
                        }
                    }
                }
            }
        }
        let trailing_prev = hist.and_then(RequestRouteHistory::last_token);
        let mut out = Vec::new();
        let mut not_used: Vec<(usize, f64)> = Vec::new();
        let mut span_best: Vec<(usize, u8)> = Vec::new();
        for layer in 0..self.layers {
            span_best.clear();
            if let Some(hist) = hist {
                for &(pos, bucket) in &span_matches {
                    for &expert in hist.experts[pos].layer(layer) {
                        let e = usize::from(expert);
                        if let Some(existing) = span_best.iter_mut().find(|&&mut (id, _)| id == e) {
                            existing.1 = existing.1.min(bucket);
                        } else {
                            span_best.push((e, bucket));
                        }
                    }
                }
            }
            not_used.clear();
            for (idx, &token) in tokens.iter().enumerate() {
                let prev = if idx > 0 { Some(tokens[idx - 1]) } else { trailing_prev };
                let stats = prev
                    .and_then(|p| self.bigrams.get(&(p, token)).map(|v| &v[layer]).filter(|s| s.seen >= 2))
                    .or_else(|| self.unigrams.get(&token).map(|v| &v[layer]).filter(|s| s.seen >= 2))
                    .or_else(|| prev.and_then(|p| self.bigrams.get(&(p, token)).map(|v| &v[layer]).filter(|s| s.seen >= 1)))
                    .or_else(|| self.unigrams.get(&token).map(|v| &v[layer]).filter(|s| s.seen >= 1));
                let Some(stats) = stats else {
                    continue;
                };
                for (expert, p) in stats.probs() {
                    let factor = (1.0 - p).max(0.0);
                    if let Some(entry) = not_used.iter_mut().find(|&&mut (e, _)| e == expert) {
                        entry.1 *= factor;
                    } else {
                        not_used.push((expert, factor));
                    }
                }
            }
            for &(expert, bucket) in &span_best {
                let p_span = if bucket == 0 { 1.0 } else { 0.75 };
                out.push((layer, expert, bucket, p_span));
            }
            for &(expert, miss_p) in &not_used {
                if span_best.iter().any(|&(e, _)| e == expert) {
                    continue;
                }
                let p_union = 1.0 - miss_p;
                let bucket = if p_union >= 0.85 {
                    0
                } else if p_union >= 0.70 {
                    1
                } else if p_union >= 0.55 {
                    2
                } else if p_union >= 0.25 {
                    3
                } else {
                    continue;
                };
                out.push((layer, expert, bucket, p_union));
            }
        }
        out
    }
}

impl std::fmt::Debug for Ledger {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("Ledger").finish_non_exhaustive()
    }
}

impl Ledger {
    /// None published, of layers in the bank groups `groups` lists (one a
    /// layer), whose rings name `ranks` experts a row, its rates rolling on
    /// `time`'s epochs, counting the verdicts into `stands` (the ranking's
    /// rates).
    pub fn new(groups: Vec<usize>, ranks: usize, time: Time, stands: Stands) -> Self {
        let layers = groups.len();
        let calibration = {
            let times = time.lock();
            let count = groups.iter().max().map_or(0, |&group| group + 1);
            Calibration::new((0..count).map(|group| times.group_epoch(group)), ranks)
        };
        Self {
            layers: (0..layers).map(|_| BTreeMap::new()).collect(),
            groups,
            calibration,
            stands,
            time,
            reached: (0, 0),
            routed: vec![0; layers],
            published: 0,
            launches: BTreeMap::new(),
            passes: HashMap::new(),
            owed: BTreeSet::new(),
            reads: HashMap::new(),
            landed_links: BTreeSet::new(),
            spent: Vec::new(),
            awaiting: HashMap::new(),
            judged: Vec::new(),
            accepted: Vec::new(),
            draft_window: None,
            ranks,
            token_routes: TokenRoutes::new(layers),
            pending_token_routes: BTreeMap::new(),
            pending_draft_tokens: HashMap::new(),
            token_protected: Vec::new(),
            coactivation: Coactivation::new(layers),
        }
    }

    /// Predict absent experts of `layer + 1` from `layer`'s live per-row routed
    /// experts via online cross-layer co-activation `P(e_{L+1} | e_L)`.
    pub(crate) fn predict_next_layer(
        &self,
        layer: usize,
        routed_rows: &[&[u16]],
        include: impl FnMut(usize) -> bool,
    ) -> Vec<(usize, f64)> {
        self.coactivation.predict_next_layer(layer, routed_rows, include)
    }

    /// Bytes held by the ledger's combination calibration tables (charged
    /// against the load, §3.5).
    pub fn bytes(&self) -> u64 {
        self.calibration.bytes()
    }

    /// Remaining idle drive seconds in the active MTP head draft window at
    /// `now` (`0.0` outside a draft window or once its estimate has elapsed).
    pub fn draft_window_remaining(&self, now: Instant) -> f64 {
        let Some((started, estimated)) = self.draft_window else {
            return 0.0;
        };
        (estimated - now.saturating_duration_since(started).as_secs_f64()).max(0.0)
    }

    /// Whether an MTP head draft window is currently active.
    pub fn in_draft_window(&self) -> bool {
        self.draft_window.is_some()
    }

    /// The latest decode step currently begun and not yet ended.
    pub fn latest_active_step(&self) -> Option<Step> {
        self.launches.keys().next_back().copied()
    }

    /// The host has seen step `step`'s route at `layer`.
    pub fn reach(&mut self, step: Step, layer: usize) {
        self.reached = self.reached.max((step, layer));
    }

    /// The latest route the host has seen.
    pub fn reached(&self) -> (Step, usize) {
        self.reached
    }

    /// A ring showed step `step`'s route at `layer` done, its request
    /// there out.
    pub fn route_seen(&mut self, step: Step, layer: usize) {
        self.routed[layer] = self.routed[layer].max(step);
    }

    /// The latest step whose route at `layer` a ring showed done.
    pub fn routed(&self, layer: usize) -> Step {
        self.routed[layer]
    }

    /// `layer`'s group's epoch now, which its combination rates roll on.
    fn epoch(&self, layer: usize) -> u64 {
        self.time.lock().group_epoch(self.groups[layer])
    }

    /// Learn what another thread told ([`Told`]), in the order told. What a
    /// completion resolved is returned ([`Learned`]).
    pub fn tell(&mut self, told: Told) -> Learned {
        match told {
            Told::Began { step, launch: Launched::Decode { rows, padding } } => self.begin(step, rows, padding),
            Told::Began { step, launch: Launched::Grouped(requests) } => self.begin_grouped(step, &requests),
            Told::Completed { step, chose, guesses, row_experts, .. } => return self.complete(step, &chose, guesses, &row_experts),
            Told::Ended { step, completed } => self.expire(step, completed),
            Told::Decided { step, request, verdict } => self.verdict(step, request, &verdict),
            Told::Discarded { step, request } => self.discard(step, request),
            Told::Closed(request) => self.close(request),
            Told::MergeRequest { from, into } => self.merge_request(from, into),
            Told::DraftWindow { estimated_seconds } => {
                assert!(
                    estimated_seconds.is_finite() && estimated_seconds >= 0.0,
                    "draft window duration must be finite and non-negative, got {estimated_seconds}"
                );
                self.draft_window = (estimated_seconds > 0.0).then(|| (Instant::now(), estimated_seconds));
            }
            Told::DraftTokens { request, tokens } => self.draft_tokens(request, &tokens),
            Told::PromptRoutes { tokens, row_requests, layer_routes, selected } => {
                let closed = std::collections::HashSet::new();
                self.observe_prompt_slice(&tokens, &row_requests, &layer_routes, selected, 0..tokens.len(), &closed);
            }
        }
        Learned::default()
    }

    /// Observe a bounded row slice `range` of a completed prompt's routing
    /// records into `coactivation` and `token_routes`, skipping per-request
    /// history updates for requests in `closed_requests` while preserving
    /// immutable request boundaries for bigram extraction.
    pub fn observe_prompt_slice(
        &mut self,
        tokens: &[TokenId],
        row_requests: &[Option<RequestId>],
        layer_routes: &[Vec<u16>],
        selected: usize,
        range: std::ops::Range<usize>,
        closed_requests: &std::collections::HashSet<RequestId>,
    ) {
        self.coactivation.observe_prompt_range(layer_routes, selected, range.clone());
        self.token_routes.observe_prompt_range(tokens, row_requests, layer_routes, selected, range, closed_requests);
    }

    /// End any contiguous per-request token/route span in `per_request` for
    /// `request` when deferred prompt rows are skipped or evicted so later
    /// observations cannot falsely match across the missing gap.
    pub fn clear_request_history(&mut self, request: RequestId) {
        self.token_routes.per_request.remove(&request);
    }

    /// How step `step`'s batch row `row` names its experts, its ring
    /// carrying the step's guess kinds (RING_GUESSES): exact where the step
    /// is no decode launch begun (its rows are all exact, of its own step: a
    /// launch without a decode record). A padding row (past the launch's
    /// rows, within its class) is exact: the device routes it, and resolves
    /// and reads its choices, as a row of the step. None of a front row that
    /// ran on no guess ([`ran_on`]): it names nothing. A row past the class,
    /// or a guess kind of a row that is no front row, is the device's broken
    /// invariant.
    pub fn row(&self, step: Step, row: usize, guesses: u32) -> Option<Origin> {
        let Some(launch) = self.launches.get(&step) else {
            return Some(Origin::Exact);
        };
        let kind = ran_on(guesses, row);
        let Some(decoded) = launch.rows.get(row) else {
            let rows = launch.rows.len();
            assert!(row < rows + launch.padding, "step {step}'s ring names batch row {row} of its {rows} and {} padding", launch.padding);
            assert!(kind.is_none(), "step {step}'s ring gives its padding row {row} a guess");
            return Some(Origin::Exact);
        };
        let Some(ahead) = decoded.ahead else {
            assert!(kind.is_none(), "step {step}'s ring gives its row {row} a guess, which is no front row");
            return Some(Origin::Exact);
        };
        let front = match ahead.front() {
            true => Some(kind?),
            false => {
                assert!(kind.is_none(), "step {step}'s ring gives its row {row} a guess, which is no front row");
                None
            }
        };
        let lineage = Lineage { request: decoded.request, row, guessed: ahead.guessed() };
        let row = Row { index: ahead.row(), front };
        let when = match ahead.exact_in() {
            0 => When::Step(step),
            exact_in => {
                let pass = launch.pass(decoded.request) + u64::from(exact_in);
                match self.bound(decoded.request, pass) {
                    Some(bound) => When::Step(bound),
                    None => When::Pass { request: decoded.request, pass, estimate: step + Step::from(exact_in) },
                }
            }
        };
        Some(Origin::Ahead { row, when, lineage })
    }

    /// The step of `request`'s `pass`-th pass, if it has begun.
    fn bound(&self, request: RequestId, pass: u64) -> Option<Step> {
        self.launches.iter().find(|(_, launch)| launch.passes.contains(&(request, pass))).map(|(&step, _)| step)
    }

    /// A decode launch of step `step` begins with `rows`: each of its
    /// requests' next pass, which binds the names waiting for it, and which
    /// awaits its verdict where it runs rows ahead: acceptable rows, or front
    /// rows (a pass's front rows are its ahead rows, in depth order,
    /// [`crate::Rows`]), from its exact row's position.
    fn begin(&mut self, step: Step, rows: Box<[DecodeRow]>, padding: usize) {
        self.draft_window = None;
        let mut passes: Vec<(RequestId, u64)> = Vec::new();
        let mut ahead: BTreeMap<RequestId, Awaiting> = BTreeMap::new();
        for (index, row) in rows.iter().enumerate() {
            if let Some(of) = row.ahead {
                let exact = rows.iter().filter(|other| other.request == row.request && other.ahead.is_none()).map(|other| other.position).max();
                let awaiting = ahead.entry(row.request).or_insert_with(|| Awaiting {
                    exact: exact.expect("a pass's rows ahead follow its exact row"),
                    acceptable: usize::from(of.acceptable()),
                    decided: false,
                    fronted: Fronted::Without,
                });
                if of.front() {
                    awaiting.fronted = match awaiting.fronted {
                        Fronted::Without => Fronted::Running { first: index, rows: 1 },
                        Fronted::Running { first, rows } => Fronted::Running { first, rows: rows + 1 },
                        Fronted::Rows(_) | Fronted::Unread => unreachable!("a launch's pass runs"),
                    };
                }
            }
            if passes.iter().any(|&(request, _)| request == row.request) {
                continue;
            }
            let count = self.passes.entry(row.request).or_insert(0);
            *count += 1;
            passes.push((row.request, *count));
        }
        for (request, awaiting) in ahead {
            self.awaiting.entry(request).or_default().insert(step, awaiting);
        }
        self.each(|interest| match interest.when {
            When::Pass { request, pass, .. } if passes.contains(&(request, pass)) => {
                interest.when = When::Step(step);
                true
            }
            _ => false,
        });
        for read in self.reads.values_mut() {
            if let IssuedTarget::Pass(request, pass) = read.target {
                if passes.contains(&(request, pass)) {
                    read.target = IssuedTarget::Bound(step);
                }
            }
        }
        for &(request, _) in &passes {
            self.pending_draft_tokens.remove(&request);
        }
        let mut req_tokens: BTreeMap<RequestId, Vec<TokenId>> = BTreeMap::new();
        for row in rows.iter() {
            if let Some(tok) = row.token {
                req_tokens.entry(row.request).or_default().push(tok);
            }
        }
        self.launches.insert(step, Launch { rows, padding, passes });
        self.token_protected.clear();
        for (&request, tokens) in &req_tokens {
            self.publish_token_routes(Some(request), When::Step(step), step, tokens);
        }
    }

    /// Buffer drafted/anchor tokens for `request`'s upcoming burst and publish
    /// token-conditioned `Source::Token` interests bound to `request`'s next pass.
    fn draft_tokens(&mut self, request: RequestId, tokens: &[TokenId]) {
        if tokens.is_empty() || self.layers.is_empty() {
            return;
        }
        let buffered = self.pending_draft_tokens.entry(request).or_default();
        for &tok in tokens {
            if buffered.len() < super::DEPTHS {
                buffered.push(tok);
            }
        }
        let snapshot = buffered.clone();
        let next_pass = self.passes.get(&request).copied().unwrap_or(0) + 1;
        let estimate = self.latest_active_step().unwrap_or(self.reached.0).saturating_add(1);
        self.token_protected.clear();
        self.publish_token_routes(Some(request), When::Pass { request, pass: next_pass, estimate }, estimate, &snapshot);
    }

    /// `Source::Token` predictions (`p > 0.0`) from the most recent
    /// `Told::DraftTokens` or `Told::Began` publication, priced continuously
    /// against victim reuse rank in `Directory::set_token_reads`.
    pub fn token_protected(&self) -> &[((usize, usize), Step, f64)] {
        &self.token_protected
    }

    /// Publish `Source::Token` predictions for `tokens` into `NameLedger`,
    /// forwarding positive-probability entries for continuous `Directory`
    /// reuse-rank pricing.
    fn publish_token_routes(&mut self, request: Option<RequestId>, when: When, step: Step, tokens: &[TokenId]) {
        if self.ranks == 0 || tokens.is_empty() {
            return;
        }
        let predictions = self.token_routes.predict(request, tokens);
        if predictions.is_empty() {
            return;
        }
        let max_rank = (self.ranks - 1).min(u8::MAX as usize) as u8;
        let now = Instant::now();
        for (layer, expert, bucket, p_union) in predictions {
            if p_union.is_finite() && p_union > 0.0 {
                self.token_protected.push(((layer, expert), step, p_union));
            }
            let name = Name {
                source: Source::Token,
                when,
                rank: bucket.min(max_rank),
                from: At::whole(step, 0),
                candidate: true,
                lineage: None,
            };
            self.publish(layer, expert, name, now);
        }
    }

    /// A grouped launch of step `step` begins, `requests` running rows
    /// ahead in it: each such pass awaits its verdict. Its rows name
    /// nothing ahead, so it binds no name and is bound by none.
    fn begin_grouped(&mut self, step: Step, requests: &[RequestId]) {
        self.draft_window = None;
        for &request in requests {
            // A grouped pass's decision judges its proposals alone: the
            // truths it learns judge no front row (a request decoding in
            // front rows runs no grouped verification).
            self.awaiting.entry(request).or_default().insert(step, Awaiting { exact: 0, acceptable: 0, decided: false, fronted: Fronted::Without });
        }
    }

    /// `name` wants `expert` of `layer`, named at `at`. The same
    /// producer's later publication ([`Interest::same`]) replaces its
    /// earlier (a ring read again names the same experts), keeping its
    /// place in the order and when it was first named. Of a new interest,
    /// the probability its expert is used at its step, as the names live
    /// there now say ([`Entry::chance`]), is returned; none where it
    /// replaced its producer's earlier publication.
    pub fn publish(&mut self, layer: usize, expert: usize, name: Name, at: Instant) -> Option<f64> {
        let Name { source, when, rank, from, candidate, lineage } = name;
        let step = when.step();
        self.published += 1;
        let interest = Interest { source, when, rank, from, candidate, lineage, named: at, passed: None, fell: false, order: self.published };
        let (group, epoch) = (self.groups[layer], self.epoch(layer));
        let entry = self.layers[layer].entry(expert).or_default();
        let new = match entry.interests.iter_mut().find(|held| held.same(&interest)) {
            Some(held) => {
                *held = Interest { order: held.order, named: held.named, ..interest };
                false
            }
            None => {
                entry.interests.push(interest);
                true
            }
        };
        new.then(|| entry.chance(step, &mut self.calibration, group, epoch))
    }

    /// The route of each bound interest of `layer` that `passed` says no
    /// read can serve any more has passed it, seen at `at`: it wants no
    /// read, and waits for its step's outcome. An exact request passes as
    /// any source does, so its certainty no longer hides a later step's
    /// want of the expert (a front row's name for the next step). The
    /// experts whose aggregate it changed, for the executor to act on.
    pub fn pass(&mut self, layer: usize, at: Instant, passed: impl Fn(&Interest) -> bool) -> Vec<usize> {
        let mut changed = Vec::new();
        for (&expert, entry) in &mut self.layers[layer] {
            let mut any = false;
            for interest in entry.interests.iter_mut().filter(|interest| interest.passed.is_none() && interest.bound()) {
                if passed(interest) {
                    interest.passed = Some(at);
                    any = true;
                }
            }
            if any {
                changed.push(expert);
            }
        }
        changed
    }

    /// Step `step` completed, its exact rows having chosen at each layer
    /// the experts `chose` lists (ascending), its front rows running on
    /// guesses of the kinds `guesses` holds (none where no record carried
    /// them): every interest of the step ends, each combination a read's
    /// admission for it was decided on counts its outcome, and each layer
    /// forms its demand cohort ([`Cohort`]). The one resolution of every
    /// source, linear in the layer's entries. Each front row of its passes
    /// awaiting their verdicts takes its guess's kind; one of a request
    /// closed since its launch began is judged by none.
    fn complete(&mut self, step: Step, chose: &[Vec<Chosen>], guesses: Option<u32>, row_experts: &[Vec<(u8, u16)>]) -> Learned {
        let mut learned = Learned::default();
        for (layer, chose) in chose.iter().enumerate() {
            self.resolve(step, layer, chose, &mut learned);
        }
        self.coactivation.observe_decode(row_experts);
        if let Some(launch) = self.launches.get(&step) {
            let mut verifiers: Vec<RequestId> = Vec::new();
            for row in launch.rows.iter() {
                if row.ahead.is_some_and(|a| !a.front()) && !verifiers.contains(&row.request) {
                    verifiers.push(row.request);
                }
            }
            // Observe exact rows of non-verifying requests immediately; defer
            // verifying requests until `verdict()` so rejected/discarded rows
            // never pollute `TokenRoutes`.
            self.token_routes.observe_where(&launch.rows, row_experts, |row| {
                row.ahead.is_none() && !verifiers.contains(&row.request)
            });
            if !verifiers.is_empty() {
                self.pending_token_routes.insert(
                    step,
                    PendingTokenRoutes {
                        rows: launch.rows.clone(),
                        row_experts: row_experts.to_vec(),
                        remaining: verifiers,
                    },
                );
            }
        }
        let Some(launch) = self.launches.get(&step) else {
            return learned;
        };
        let mut requests = launch.rows.iter().filter(|row| row.ahead.is_some_and(|ahead| ahead.front())).map(|row| row.request).collect::<Vec<_>>();
        requests.dedup();
        for request in requests {
            let Some(passes) = self.awaiting.get_mut(&request) else {
                // Closed since its launch began: its front rows are judged
                // by none (`close` judged none, as it awaited a launch).
                continue;
            };
            let awaiting = passes.get_mut(&step).unwrap_or_else(|| panic!("{request:?}'s pass of step {step} completed, awaiting no verdict"));
            let Fronted::Running { first, rows } = awaiting.fronted else {
                panic!("step {step}'s front rows completed twice");
            };
            // Its guessed rows lead its idle ones, which ran on no guess.
            awaiting.fronted = match guesses.map(|guesses| Kinds::of(guesses, first)) {
                Some(kinds) => match (0..rows).take_while(|&depth| kinds.at(usize::from(depth)).is_some()).count() as u8 {
                    0 => Fronted::Unread,
                    guessed => Fronted::Rows(FrontPass { first, kinds, rows: guessed, stood: 0, tokens: None }),
                },
                None => Fronted::Unread,
            };
        }
        learned
    }

    /// Step `step`'s resolution at `layer`, its exact rows having chosen
    /// `chose` there. Its cohort is formed here, once: each chosen expert
    /// a read ahead saves ([`Chosen::saves`]) that the tier did not serve
    /// missed; one it served from a record a read ahead landed for this
    /// step, which an exact row's hint named for it, is a saved read
    /// ([`Entry::saved`]); any other is a hit.
    fn resolve(&mut self, step: Step, layer: usize, chose: &[Chosen], learned: &mut Learned) {
        debug_assert!(chose.windows(2).all(|pair| pair[0].expert < pair[1].expert), "a layer's choices ascend, once each");
        let (group, epoch) = (self.groups[layer], self.epoch(layer));
        let Self { layers, calibration, owed, reads, landed_links, spent, .. } = self;
        for chosen in chose {
            // The chosen experts a read ahead was issued for, unspent until
            // now: used.
            let read = reads.remove(&(layer, chosen.expert));
            if let Some(Issued { basis, depth, verify, bytes, fell, .. }) = read {
                spent.push(Spent::Used { basis, depth, verify, fell, bytes });
            }
        }
        landed_links.retain(|&(s, l, _)| !(s <= step && l == layer));
        // Any read ahead bound to this step (or earlier) at `layer` that was
        // not chosen here is now settled unused. Reads still pending for a
        // future step (`Pass` or `Bound(target)` with `target > step`) stay live.
        reads.retain(|&(l, _), read| {
            if l == layer && matches!(read.target, IssuedTarget::Bound(target) if target <= step) {
                spent.push(Spent::Unused {
                    basis: read.basis,
                    depth: read.depth,
                    verify: read.verify,
                    fell: read.fell,
                    bytes: read.bytes,
                });
                false
            } else {
                true
            }
        });
        let mut emptied = Vec::new();
        for (&expert, entry) in &mut layers[layer] {
            let chosen = chose.binary_search_by_key(&expert, |chosen| chosen.expert).ok().map(|at| chose[at]);
            let used = chosen.is_some_and(|chosen| chosen.saves);
            let early = used && chosen.is_some_and(|chosen| chosen.tier);
            // Each combination a read's admission for the step was decided
            // on: its outcome, once each.
            entry.decided.retain(|&(at, combination)| {
                if at != step {
                    return true;
                }
                calibration.count(group, combination, epoch, used);
                false
            });
            let before = entry.interests.len();
            entry.interests.retain(|interest| {
                if interest.when != When::Step(step) {
                    return true;
                }
                if let (Some(_), false) = (interest.kind(), interest.fell) {
                    let Interest { source, candidate, .. } = *interest;
                    learned.resolved.push(Resolved { source, layer, expert, candidate, routed: chosen.is_some(), used, early });
                }
                false
            });
            if entry.interests.len() != before {
                owed.insert((layer, expert));
            }
            if entry.interests.is_empty() {
                emptied.push(expert);
            }
        }
        for expert in emptied {
            self.layers[layer].remove(&expert);
        }
    }

    /// The entry of `request`'s pass of step `step`, which awaits its
    /// verdict: ended now. One that awaits none, or whose verdict came, is
    /// a broken invariant.
    fn awaited(&mut self, step: Step, request: RequestId) -> Awaiting {
        let awaiting = self
            .awaiting
            .get_mut(&request)
            .and_then(|passes| passes.remove(&step))
            .filter(|awaiting| !awaiting.decided)
            .unwrap_or_else(|| panic!("{request:?}'s pass of step {step} awaits no verdict"));
        assert!(!matches!(awaiting.fronted, Fronted::Running { .. }), "{request:?}'s pass of step {step} ended before its launch completed");
        awaiting
    }

    /// Request `request`'s pass of step `step` was decided ([`Verdict`]):
    /// its acceptable rows' guesses count into the stands up to the first
    /// wrong one, and the names the pass's rows past it named drop; its
    /// front rows await their positions' truths, which this decision and
    /// the request's later ones learn ([`Self::judge`]). Only the judged
    /// pass's names drop: a later pass of the request runs on the chain made
    /// behind its predecessor from that pass's consistent rows alone
    /// (`guess_chain`), which no earlier guess's fall touches. A dropped name is unresolved, wanted
    /// by no step, so an unbegun read it alone wanted cancels and a begun
    /// one lands and falls to the ranking.
    fn verdict(&mut self, step: Step, request: RequestId, verdict: &Verdict) {
        let mut awaiting = self.awaited(step, request);
        let exact = awaiting.exact;
        let acceptable_count = verdict.acceptable.len();
        let stood = verdict.acceptable.iter().take_while(|&&stood| stood).count();
        if let Some(pending) = self.pending_token_routes.get_mut(&step) {
            if let Some(pos) = pending.remaining.iter().position(|&id| id == request) {
                pending.remaining.swap_remove(pos);
                self.token_routes.observe_where(&pending.rows, &pending.row_experts, |row| {
                    row.request == request
                        && match row.ahead {
                            None => true,
                            Some(a) => !a.front() && usize::from(a.row()) < stood,
                        }
                });
                if pending.remaining.is_empty() {
                    self.pending_token_routes.remove(&step);
                }
            }
        }
        for (depth, &guess) in verdict.acceptable.iter().enumerate().take(stood + 1) {
            self.stands.count(depth + 1, Form::Verify, guess);
            let depth = u8::try_from(depth + 1).expect("a pass's acceptable rows fit a byte");
            self.accepted.push(Accepted { depth, stood: guess });
        }
        if stood < acceptable_count {
            // Early rejection: cancel rejected acceptable rows AND all trailing
            // front rows (`lineage.guessed > stood`) and drop `Awaiting`.
            self.fall(request, step, stood);
            if let Fronted::Rows(pass) = awaiting.fronted {
                self.judged.extend(pass.pending(step));
            }
        } else {
            match &mut awaiting.fronted {
                Fronted::Without => {}
                // Of no kind: it counts into no stand, but its first guess's
                // fall against `truths[K]` drops all trailing front rows.
                Fronted::Unread => {
                    if verdict.front.first().zip(verdict.truths.get(acceptable_count)).is_some_and(|(guess, truth)| guess != truth) {
                        self.fall(request, step, acceptable_count);
                    }
                }
                Fronted::Running { .. } => unreachable!("an awaited pass's launch completed"),
                Fronted::Rows(pass) => {
                    assert_eq!(verdict.front.len(), usize::from(pass.rows), "{request:?}'s verdict of step {step} judges its front rows");
                    pass.tokens = Some(verdict.front.clone());
                    awaiting.decided = true;
                    self.awaiting.get_mut(&request).expect("an awaiting request").insert(step, awaiting);
                }
            }
        }
        self.judge(request, step, exact, &verdict.truths);
    }

    /// The `truths` a decision of `request`'s pass of step `step` learned,
    /// of the positions after its exact row's (`exact`), judge each front
    /// row of the request's decided passes up to it whose token is at one
    /// of them, its shallower rows having stood: each counts into the
    /// stands at its depth and kind; a fall drops the names its pass's rows
    /// from it on named, and leaves the deeper rows unjudged. A front row
    /// whose position the truths passed with no decision learning it (a
    /// pass between ran no rows ahead) is left unjudged with every row
    /// deeper. A pass none of whose rows awaits a judgment any more leaves.
    fn judge(&mut self, request: RequestId, step: Step, exact: u64, truths: &[TokenId]) {
        let Some(passes) = self.awaiting.get_mut(&request) else {
            return;
        };
        let learned = exact + truths.len() as u64;
        let mut fell = Vec::new();
        let mut done = Vec::new();
        for (&of, awaiting) in passes.range_mut(..=step) {
            let Awaiting { exact: base, acceptable, decided: true, fronted: Fronted::Rows(pass) } = awaiting else {
                continue;
            };
            let front_base = *base + *acceptable as u64;
            let tokens = pass.tokens.as_ref().expect("a decided pass holds its front tokens");
            while pass.stood < pass.rows {
                let depth = pass.stood + 1;
                let position = front_base + u64::from(depth);
                if position > learned {
                    break;
                }
                let kind = pass.kinds.at(usize::from(depth) - 1).expect("a front pass's row has its kind");
                let truth = position.checked_sub(exact + 1).and_then(|at| truths.get(at as usize));
                let Some(&truth) = truth else {
                    // Passed with no decision learning its truth.
                    self.judged.extend(pass.pending(of));
                    pass.stood = pass.rows;
                    break;
                };
                let stood = tokens[usize::from(depth) - 1] == truth;
                self.stands.count(usize::from(depth), Form::Front, stood);
                self.judged.push(Judged { step: of, row: pass.first + usize::from(depth) - 1, depth, kind, stood: Some(stood) });
                if !stood {
                    fell.push((of, *acceptable + usize::from(depth - 1)));
                    pass.stood = depth;
                    self.judged.extend(pass.pending(of));
                    pass.stood = pass.rows;
                    break;
                }
                pass.stood = depth;
            }
            if pass.stood == pass.rows {
                done.push(of);
            }
        }
        for of in done {
            passes.remove(&of);
        }
        for (of, stood) in fell {
            self.fall(request, of, stood);
        }
    }

    /// The names `request`'s pass of step `step` published from its rows
    /// past its first `stood` guesses fall: they want no read, and a read
    /// one led falls with it (its name's guess is no step's), but each
    /// stays for its step's outcome ([`Interest::fell`]).
    fn fall(&mut self, request: RequestId, step: Step, stood: usize) {
        let fallen = |interest: &Interest| {
            interest.from.point.sequence == step && interest.lineage.is_some_and(|lineage| lineage.request == request && usize::from(lineage.guessed.get()) > stood)
        };
        let Self { layers, owed, reads, spent, .. } = self;
        for (layer, entries) in layers.iter_mut().enumerate() {
            for (&expert, entry) in entries.iter_mut() {
                let mut any = false;
                for interest in entry.interests.iter_mut().filter(|interest| !interest.fell && fallen(interest)) {
                    interest.fell = true;
                    any = true;
                    if let Some(read) = reads.get_mut(&(layer, expert)).filter(|read| read.led == interest.order && !read.fell) {
                        read.fell = true;
                        spent.push(Spent::Fell { basis: read.basis, bytes: read.bytes });
                    }
                }
                if any {
                    owed.insert((layer, expert));
                }
            }
        }
    }

    /// Request `request`'s pass of step `step` was discarded: it is judged
    /// by none, and the names its rows published drop, as a pass's that
    /// never completed. A request closed since awaits nothing: its passes
    /// and names went with it.
    fn discard(&mut self, step: Step, request: RequestId) {
        if let Some(pending) = self.pending_token_routes.get_mut(&step) {
            pending.remaining.retain(|&id| id != request);
            if pending.remaining.is_empty() {
                self.pending_token_routes.remove(&step);
            }
        }
        if !self.awaiting.contains_key(&request) {
            return;
        }
        if let Fronted::Rows(pass) = self.awaited(step, request).fronted {
            self.judged.extend(pass.pending(step));
        }
        self.drop_where(|interest| interest.lineage.is_some_and(|lineage| lineage.request == request) && interest.from.point.sequence == step);
    }

    /// Request `request` closed: every name its rows published drops, its
    /// passes are forgotten, and its front rows awaiting judgments are
    /// judged by none.
    fn close(&mut self, request: RequestId) {
        self.passes.remove(&request);
        self.pending_draft_tokens.remove(&request);
        self.token_routes.remove_request(request);
        self.pending_token_routes.retain(|_, pending| {
            pending.remaining.retain(|&id| id != request);
            !pending.remaining.is_empty()
        });
        for (step, awaiting) in self.awaiting.remove(&request).unwrap_or_default() {
            if let Fronted::Rows(pass) = awaiting.fronted {
                self.judged.extend(pass.pending(step));
            }
        }
        self.drop_where(|interest| {
            interest.lineage.is_some_and(|lineage| lineage.request == request)
                || matches!(interest.when, When::Pass { request: of, .. } if of == request)
        });
        let Self { reads, spent, .. } = self;
        reads.retain(|_, read| {
            if matches!(read.target, IssuedTarget::Pass(r, _) if r == request) {
                spent.push(Spent::Unused {
                    basis: read.basis,
                    depth: read.depth,
                    verify: read.verify,
                    fell: read.fell,
                    bytes: read.bytes,
                });
                false
            } else {
                true
            }
        });
    }

    /// Merge an ephemeral transactional working request `from` into its caller
    /// request `into` and retire `from`.
    fn merge_request(&mut self, from: RequestId, into: RequestId) {
        if from == into {
            return;
        }
        if let Some(passes) = self.passes.remove(&from) {
            *self.passes.entry(into).or_default() += passes;
        }
        self.token_routes.merge_request(from, into);
        self.close(from);
    }

    /// A front ring of `request`'s pass of step `step` at `layer` is read:
    /// every live name an earlier pass of the request's front rows
    /// published at the layer drops. The later pass's rows guess every
    /// position the earlier's still wanted, on more verified tokens, so a
    /// position is named once (a combination would hold one token's route
    /// once per pass that named it); an earlier name of
    /// this step's own token has passed, its exact route there run before
    /// its front ring. A read one led keeps its fate, which the later
    /// pass's name of the same expert, or none, decides; an unbegun one
    /// nothing wants any more cancels.
    pub fn supersede(&mut self, layer: usize, request: RequestId, step: Step) {
        let Self { layers, owed, .. } = self;
        layers[layer].retain(|&expert, entry| {
            let before = entry.interests.len();
            entry.interests.retain(|interest| {
                let superseded = matches!(interest.source, Source::Ahead(row) if !row.acceptable())
                    && interest.from.point.sequence < step
                    && interest.lineage.is_some_and(|lineage| lineage.request == request);
                !superseded
            });
            if entry.interests.len() != before {
                owed.insert((layer, expert));
            }
            !entry.interests.is_empty()
        });
    }

    /// Step `step` ended, `completed` or not: its bound interests no
    /// completion resolved end, at every layer; a launch that never
    /// completed awaits no verdict, and takes the names its ahead rows
    /// published with it; and names still waiting for a later pass are
    /// dated past it.
    fn expire(&mut self, step: Step, completed: bool) {
        self.launches.remove(&step);
        if !completed {
            for passes in self.awaiting.values_mut() {
                passes.remove(&step);
            }
        }
        self.drop_where(|interest| interest.when == When::Step(step) || (!completed && interest.lineage.is_some() && interest.from.point.sequence == step));
        self.each(|interest| {
            if let When::Pass { estimate, .. } = &mut interest.when {
                if *estimate <= step {
                    *estimate = step + 1;
                    return true;
                }
            }
            false
        });
    }

    /// Drop every interest `drop` names, owing a derivation to each expert
    /// it changed. A read ahead an ahead row's name led falls with it: that
    /// name's guess is no step's.
    fn drop_where(&mut self, drop: impl Fn(&Interest) -> bool) {
        let Self { layers, owed, reads, spent, .. } = self;
        for (layer, entries) in layers.iter_mut().enumerate() {
            entries.retain(|&expert, entry| {
                let before = entry.interests.len();
                entry.interests.retain(|interest| {
                    if !drop(interest) {
                        return true;
                    }
                    if let Some(read) = reads.get_mut(&(layer, expert)).filter(|read| read.led == interest.order && !read.fell && interest.lineage.is_some()) {
                        read.fell = true;
                        spent.push(Spent::Fell { basis: read.basis, bytes: read.bytes });
                    }
                    false
                });
                if entry.interests.len() != before {
                    owed.insert((layer, expert));
                }
                !entry.interests.is_empty()
            });
        }
    }

    /// Change every interest `change` changes (true where it did), owing a
    /// derivation to each expert it changed.
    fn each(&mut self, mut change: impl FnMut(&mut Interest) -> bool) {
        let Self { layers, owed, .. } = self;
        for (layer, entries) in layers.iter_mut().enumerate() {
            for (&expert, entry) in entries.iter_mut() {
                let mut any = false;
                for interest in &mut entry.interests {
                    any |= change(interest);
                }
                if any {
                    owed.insert((layer, expert));
                }
            }
        }
    }

    /// A read ahead of `bytes` of `expert` of `layer` was issued at `at`,
    /// `led` the live interest that led its aggregate ([`Scheduled::leading`]):
    /// its bytes are this interest's until their fate is known ([`Spent`]),
    /// and its issue time and landing time ([`Self::landed`]) measure its
    /// landing duration for the step's cohort ([`Entry::saved`]).
    pub fn issued(&mut self, layer: usize, expert: usize, led: &Interest, bytes: u64, at: Instant) {
        let target = match led.when {
            When::Step(step) => IssuedTarget::Bound(step),
            When::Pass { request, pass, .. } => IssuedTarget::Pass(request, pass),
        };
        let read = Issued {
            basis: Basis::of(led.source),
            depth: led.source.depth(),
            verify: led.source.verifies(),
            led: led.order,
            bytes,
            fell: false,
            step: led.step(),
            target,
            issued: at,
            landed: None,
        };
        if let Some(Issued { basis, depth, verify, bytes, fell, .. }) = self.reads.insert((layer, expert), read) {
            self.spent.push(Spent::Unused { basis, depth, verify, fell, bytes });
        }
    }

    /// The read ahead of `expert` of `layer` landed at `at`.
    pub fn landed(&mut self, layer: usize, expert: usize, at: Instant) {
        if let Some(read) = self.reads.get_mut(&(layer, expert)) {
            read.landed = Some(at);
        }
    }

    /// Record a completed Path 0 (`LinkMover`) opportunistic DMA staging copy
    /// for `(step, layer, expert)` so `residency` classifies link-staged hits
    /// without polluting Path 1 (`Drive`) `Spent` telemetry.
    pub fn link_landed(&mut self, step: Step, layer: usize, expert: usize, _issued: Instant, _landed: Instant) {
        self.landed_links.insert((step, layer, expert));
    }

    /// Whether a Path 0 (`LinkMover`) opportunistic DMA staging copy landed for
    /// `(step, layer, expert)`.
    pub fn has_link_landed(&self, step: Step, layer: usize, expert: usize) -> bool {
        self.landed_links.contains(&(step, layer, expert))
    }

    /// The read ahead of `expert` of `layer` was cancelled before any piece
    /// began.
    pub fn cancelled(&mut self, layer: usize, expert: usize) {
        if let Some(Issued { basis, depth, verify, bytes, fell, .. }) = self.reads.remove(&(layer, expert)) {
            self.spent.push(Spent::Cancelled { basis, depth, verify, fell, bytes });
        }
    }

    /// An exact row requested `expert` of `layer` absent, a read ahead of
    /// it in flight where `reading`: that read is used; with none in flight
    /// a read ahead of it landed and was evicted unused (or failed), and
    /// the request reads it anew.
    pub fn requested(&mut self, layer: usize, expert: usize, reading: bool) {
        if let Some(Issued { basis, depth, verify, bytes, fell, .. }) = self.reads.remove(&(layer, expert)) {
            if reading {
                self.spent.push(Spent::Used { basis, depth, verify, fell, bytes });
            } else {
                self.spent.push(Spent::Unused { basis, depth, verify, fell, bytes });
            }
        }
    }

    /// The reads ahead's fates learned since last taken.
    pub fn take_spent(&mut self) -> Vec<Spent> {
        std::mem::take(&mut self.spent)
    }

    /// The guesses judged since last taken: the front rows', one for each
    /// front row of a completed pass, once its request's verdict on the
    /// pass came or the request closed; and the acceptable rows', each of
    /// a decided pass up to its first that fell.
    pub fn take_judged(&mut self) -> (Vec<Judged>, Vec<Accepted>) {
        (std::mem::take(&mut self.judged), std::mem::take(&mut self.accepted))
    }

    /// The experts told events changed since last taken, whose reads are
    /// owed a derivation: a dropped interest's read, wanted by nothing now,
    /// is wanted by none ([`Self::wanted`]).
    pub fn take_owed(&mut self) -> Vec<(usize, usize)> {
        std::mem::take(&mut self.owed).into_iter().collect()
    }

    /// What to do with `expert`'s read, standing as `read`, admitted by
    /// `admit`: the one function that orders every read. An expert no live
    /// interest is admitted to read is not issued, and an unbegun read of it
    /// cancels.
    pub fn act(&mut self, layer: usize, expert: usize, read: Read, admit: &impl Admit) -> Act {
        if matches!(read, Read::Landing | Read::Held) {
            return Act::Keep;
        }
        let (group, epoch) = (self.groups[layer], self.epoch(layer));
        let Self { layers, calibration, reached, .. } = self;
        let class = layers[layer].get_mut(&expert).and_then(|entry| {
            if entry.is_due(reached.0) {
                Some(Class::Due)
            } else {
                entry.admitted_class(admit, calibration, group, epoch)
            }
        });
        match (read, class) {
            (Read::Landing | Read::Held, _) => Act::Keep,
            (Read::Absent, Some(class)) => Act::Issue(class),
            (Read::Absent, None) => Act::Keep,
            (Read::Reading { .. }, Some(class)) => Act::Reprice(class),
            (Read::Reading { begun: false }, None) => Act::Cancel,
            (Read::Reading { begun: true }, None) => Act::Keep,
        }
    }

    /// Every expert with a live interest, `(layer, expert)`.
    pub fn wanted(&self) -> Vec<(usize, usize)> {
        self.layers
            .iter()
            .enumerate()
            .flat_map(|(layer, entries)| entries.iter().filter(|(_, entry)| entry.live().next().is_some()).map(move |(&expert, _)| (layer, expert)))
            .collect()
    }

    /// Whether `(layer, expert)` currently has any live interest in the ledger
    /// (used for Path 1 -> Path 0 pipeline chain-through when an NVMe landing
    /// finishes into Tier 1).
    pub fn is_wanted(&self, layer: usize, expert: usize) -> bool {
        self.layers
            .get(layer)
            .and_then(|entries| entries.get(&expert))
            .is_some_and(|entry| entry.live().next().is_some())
    }

    /// What to do with each of `experts`' moves on `path` (`PathKind::Drive`
    /// for NVMe -> RAM or `PathKind::Link` for RAM / peer -> VRAM), each
    /// standing as `read` says and admitted by its layer's `admit`, in the
    /// one order they are done in: cancellations first, then hastenings to
    /// due, then reprices before issues. On `PathKind::Drive`, expected reads
    /// order by `(step, -p, first)`; on `PathKind::Link`, expected staging
    /// moves order by `(step, layer, -p, first)` so early layers race ahead of
    /// layer-by-layer compute.
    pub fn schedule_for_path<A: Admit>(
        &mut self,
        path: perchcore_cost_model::PathKind,
        experts: impl IntoIterator<Item = (usize, usize)>,
        mut read: impl FnMut(usize, usize) -> Read,
        admit: impl Fn(usize) -> A,
    ) -> Vec<Scheduled> {
        let mut candidates: Vec<(usize, usize, Read, u8, Step, f64, u64)> = experts
            .into_iter()
            .map(|(layer, expert)| {
                let state = read(layer, expert);
                let (group, epoch) = (self.groups[layer], self.epoch(layer));
                let (step, p, first) = match self.layers[layer].get(&expert) {
                    Some(entry) => match entry.derived(&mut self.calibration, group, epoch) {
                        Some(Derived { step, p }) => {
                            let first = entry.at(step).map(|interest| interest.order).min().unwrap_or(u64::MAX);
                            (step, p, first)
                        }
                        None => (Step::MAX, 0., u64::MAX),
                    },
                    None => (Step::MAX, 0., u64::MAX),
                };
                // Evaluate unbegun queued moves ahead before new candidates so
                // already-queued moves keep their idle-compute slot without
                // oscillating, each group ordered by `(step, -p, first)`.
                let tier = match state {
                    Read::Reading { begun: false } => 0u8,
                    Read::Absent => 1,
                    _ => 2,
                };
                (layer, expert, state, tier, step, p, first)
            })
            .collect();
        // On `PathKind::Drive` (scarce NVMe budget), order by `(tier, step, -p, layer, first)`
        // so highest-probability reads take the finite window first, breaking ties by
        // earliest layer. On `PathKind::Link` (fast RAM -> VRAM staging), order by
        // `(tier, step, layer, -p, first)` so early layers race ahead of `routed_land` parks.
        candidates.sort_by(|left, right| {
            let base = left.3.cmp(&right.3).then(left.4.cmp(&right.4));
            match path {
                perchcore_cost_model::PathKind::Drive => base
                    .then(right.5.total_cmp(&left.5))
                    .then(left.0.cmp(&right.0))
                    .then(left.6.cmp(&right.6)),
                perchcore_cost_model::PathKind::Link => base
                    .then(left.0.cmp(&right.0))
                    .then(right.5.total_cmp(&left.5))
                    .then(left.6.cmp(&right.6)),
            }
        });
        let mut scheduled = candidates
            .into_iter()
            .map(|(layer, expert, state, ..)| {
                let act = self.act(layer, expert, state, &admit(layer));
                let entry = self.layers[layer].get(&expert);
                let (leading, first) = match act {
                    Act::Issue(Class::Expected { step, .. }) | Act::Reprice(Class::Expected { step, .. }) => {
                        let entry = entry.expect("an expected read has a live interest");
                        let leading = entry.leading(step).copied();
                        let first = entry.at(step).map(|interest| interest.order).min().unwrap_or(u64::MAX);
                        (leading, first)
                    }
                    _ => (None, u64::MAX),
                };
                Scheduled { layer, expert, act, leading, first }
            })
            .collect::<Vec<_>>();
        scheduled.sort_by(|left, right| {
            let rank = |scheduled: &Scheduled| match scheduled.act {
                Act::Cancel => (0u8, 0, 0, 0.),
                Act::Reprice(Class::Due) => (1, 0, 0, 0.),
                Act::Reprice(Class::Expected { step, p }) => (2, step, scheduled.layer, -p),
                Act::Issue(Class::Expected { step, p }) => (3, step, scheduled.layer, -p),
                Act::Issue(Class::Due) | Act::Keep => (4, 0, 0, 0.),
            };
            let (left_rank, right_rank) = (rank(left), rank(right));
            let base = left_rank.0.cmp(&right_rank.0).then(left_rank.1.cmp(&right_rank.1));
            match path {
                perchcore_cost_model::PathKind::Drive => base
                    .then(left_rank.3.total_cmp(&right_rank.3))
                    .then(left_rank.2.cmp(&right_rank.2))
                    .then(left.first.cmp(&right.first)),
                perchcore_cost_model::PathKind::Link => base
                    .then(left_rank.2.cmp(&right_rank.2))
                    .then(left_rank.3.total_cmp(&right_rank.3))
                    .then(left.first.cmp(&right.first)),
            }
        });
        scheduled
    }

    /// Drive-path scheduling (`PathKind::Drive`), delegating to
    /// [`Self::schedule_for_path`].
    pub fn schedule<A: Admit>(&mut self, experts: impl IntoIterator<Item = (usize, usize)>, read: impl FnMut(usize, usize) -> Read, admit: impl Fn(usize) -> A) -> Vec<Scheduled> {
        self.schedule_for_path(perchcore_cost_model::PathKind::Drive, experts, read, admit)
    }

}
