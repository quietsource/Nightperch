//! The plan of a native tuning domain: which parameters are searched
//! together, which launches can run at each point, and how a configuration
//! the search asks for is produced. Everything here is derived from the
//! checked declaration. Formation and measurement consume this plan;
//! neither happens here.
//!
//! The declared domain is never produced. Its size is the product of its
//! parameters' value counts, and every form or launch parameter a
//! declaration gains multiplies it: a group is its parameters with their
//! declared values and form flags ([`Group`]), what admits an assignment
//! of it is asked of its domain ([`Domain`]), and an assignment exists only
//! when the search asks for it, one step from one it holds, or, for the
//! rest of a group, when its domain yields it as admissible, a batch at a
//! time from a walk the restrictions prune ([`Domain::admissible`]). Planning
//! therefore takes time and memory in the number of declared parameters and
//! values, in what the restrictions leave open and in what the search
//! measures, never in their product, and
//! nothing bounds it by a count or an instant: neither would be a property
//! of the declaration, and either would change which configurations exist.
//!
//! Every implementation is planned so. One whose launches are formed
//! separately has a group per set of launches that can run together
//! ([`partition`]); one whose source is formed whole is the case of one
//! group over the whole program ([`whole`]), since its source receives
//! every entry parameter and none can be shown to belong to one launch.

use super::search::LaunchKey;
use seismic_lang::checked::{
    NativeCondition, NativeEvalError, NativeImplementation, NativeParameter, NativeSpecialization,
    NativeSpecializationError,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// What admits configurations of a planned domain, asked one configuration
/// at a time: the checked declaration for a search that forms and measures,
/// a survey's record for a replay of one. The search order asks nothing
/// else of where its configurations come from.
pub trait Domain {
    /// `base` with `parameters` at `values`, when that configuration is
    /// admissible as it stands; none when it is not.
    fn place(
        &self,
        base: &NativeSpecialization,
        parameters: &[ParameterAddress],
        values: &[u64],
    ) -> Result<Option<NativeSpecialization>, PlanError>;

    /// The admissible configuration with `parameters` at `values` nearest
    /// `base`; none when no configuration has them. Nearest is the one
    /// definition of [`TuningPartition::nearest`].
    fn nearest(
        &self,
        base: &NativeSpecialization,
        parameters: &[ParameterAddress],
        values: &[u64],
    ) -> Result<Option<NativeSpecialization>, PlanError>;

    /// The next at most `limit` assignments of `parameters` that change
    /// every one of them from `base` and that [`Domain::place`] admits
    /// under `base` (every other parameter as `base` has it), strictly
    /// after `after` when given: in the order of the declaration's walk,
    /// `parameters` in the order given, each over its declared values in
    /// declaration order, the last varying fastest. What the rest of a
    /// group is asked for from, one set of changed coordinates at a time,
    /// so a search never places what does not exist. The work of a batch
    /// is the declared assignments between the resume point and the
    /// batch's last item that no prefix of the declaration's `where`
    /// excludes (a `where` that decides no prefix, such as `A + B + C + D
    /// == 4`, walks them all to yield one item or none): never the set's
    /// whole product unless the walk is to exhaustion, and then at most
    /// the group's declared product. V4.1's Metal
    /// attention_decode declares 129,024 assignments of which 28 are
    /// admissible; a walk that placed every declared one took the tuning
    /// budget's planning time on a load, and over ten minutes in a
    /// survey's replay of thousands of searches.
    fn admissible(
        &self,
        base: &NativeSpecialization,
        parameters: &[ParameterAddress],
        after: Option<&[u64]>,
        limit: usize,
    ) -> Result<Vec<Vec<u64>>, PlanError>;

    /// The key `specialization` is expected to run under at timed point
    /// `point`, where the configuration it is a change of ran under
    /// `baseline`: what it would be measured as there, known before it is
    /// formed.
    fn forecast(
        &self,
        point: usize,
        baseline: &LaunchKey,
        specialization: &NativeSpecialization,
    ) -> LaunchKey;
}

/// How far `candidate` is from `base`: how many of `parameters` differ, and
/// over those the steps between the two values in the parameter's declared
/// values taken in numeric order ([`Group::steps`] moves along the same
/// order). Fewer parameters changed is nearer whatever the steps: a
/// parameter left alone keeps what was measured of it.
pub fn distance(
    parameters: &[(ParameterAddress, &[u64])],
    base: &NativeSpecialization,
    candidate: &NativeSpecialization,
) -> (usize, usize) {
    distance_of(
        parameters
            .iter()
            .map(|(address, values)| (*values, address.value(base), address.value(candidate))),
    )
}

/// [`distance`] over each parameter's declared values with its value in the
/// base and in the candidate, for a domain that holds its configurations'
/// values by position rather than by name.
pub(crate) fn distance_of<'v>(
    parameters: impl IntoIterator<Item = (&'v [u64], u64, u64)>,
) -> (usize, usize) {
    let mut distance = (0, 0);
    for (values, from, to) in parameters {
        if from != to {
            let between = values
                .iter()
                .filter(|value| (from.min(to)..from.max(to)).contains(*value))
                .count();
            distance = (distance.0 + 1, distance.1 + between);
        }
    }
    distance
}

/// A dynamic shape at which the consumer can measure the native entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PointShape {
    pub label: String,
    pub dimensions: BTreeMap<String, u64>,
}

/// The lexical address of one tuning parameter.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ParameterAddress {
    Entry(String),
    Launch { ordinal: usize, name: String },
}

impl ParameterAddress {
    /// The address as a declaration's walk names a parameter: its launch's
    /// ordinal, none for an entry parameter, and its name.
    pub(crate) fn site(&self) -> (Option<usize>, &str) {
        match self {
            Self::Entry(name) => (None, name),
            Self::Launch { ordinal, name } => (Some(*ordinal), name),
        }
    }

    pub(crate) fn value(&self, specialization: &NativeSpecialization) -> u64 {
        match self {
            Self::Entry(name) => specialization.param(name),
            Self::Launch { ordinal, name } => specialization.launch_param(*ordinal, name),
        }
        .expect("an admissible specialization values every parameter")
    }

    pub(crate) fn set(
        &self,
        specialization: NativeSpecialization,
        value: u64,
    ) -> NativeSpecialization {
        match self {
            Self::Entry(name) => specialization.with_param(name.clone(), value),
            Self::Launch { ordinal, name } => {
                specialization.with_launch_param(*ordinal, name.clone(), value)
            }
        }
    }

    fn name(&self) -> &str {
        match self {
            Self::Entry(name) | Self::Launch { name, .. } => name,
        }
    }
}

/// Code arguments in the same order as the launch's template header:
/// received entry parameters first, then launch-local parameters.
pub fn code_values(
    implementation: &NativeImplementation,
    specialization: &NativeSpecialization,
    launch: usize,
) -> Vec<u64> {
    implementation
        .code_parameters(launch)
        .into_iter()
        .map(|(local, name)| match local {
            false => specialization.param(name).expect("validated entry code parameter"),
            true => specialization
                .launch_param(launch, name)
                .expect("validated launch code parameter"),
        })
        .collect()
}

/// The instances of one launch a compile forms: those the configurations
/// about to be measured run, and no others. There is no set of a launch's
/// instances apart from a request for some.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct LaunchSource {
    pub ordinal: usize,
    pub variants: Vec<LaunchVariant>,
}

/// One instance of a launch: the values of the code parameters it owns and,
/// when its group size reads only static dimensions and parameters, that
/// size, which a Metal pipeline is formed to admit.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct LaunchVariant {
    pub code: Vec<u64>,
    pub group_size: Option<[u64; 3]>,
}

/// Every assignment of some value lists, the last varying fastest, produced
/// one at a time: the lists are held, never their product.
struct Assignments<'v> {
    values: Vec<&'v [u64]>,
    next: Option<Vec<usize>>,
}

impl<'v> Assignments<'v> {
    fn of(values: Vec<&'v [u64]>) -> Self {
        let next = values
            .iter()
            .all(|values| !values.is_empty())
            .then(|| vec![0; values.len()]);
        Self { values, next }
    }
}

impl Iterator for Assignments<'_> {
    type Item = Vec<u64>;

    fn next(&mut self) -> Option<Vec<u64>> {
        let current = self.next.take()?;
        let assignment = current
            .iter()
            .zip(&self.values)
            .map(|(index, values)| values[*index])
            .collect();
        let mut following = current;
        for position in (0..following.len()).rev() {
            if following[position] + 1 < self.values[position].len() {
                following[position] += 1;
                self.next = Some(following);
                break;
            }
            following[position] = 0;
        }
        Some(assignment)
    }
}

/// Every non-empty subset of the positions `0..of`, one at a time, nearest
/// first: the fewer positions first and, of one number, in lexicographic
/// order. The order in which a change of a configuration is looked for
/// coordinate by coordinate, by [`TuningPartition::nearest`] and by a
/// search asking for the rest of a group: one coordinate changed, then two,
/// and so on.
pub(crate) struct Subsets {
    of: usize,
    next: Option<Vec<usize>>,
}

impl Subsets {
    pub(crate) fn nearest_first(of: usize) -> Self {
        Self {
            of,
            next: (of > 0).then(|| vec![0]),
        }
    }
}

impl Iterator for Subsets {
    type Item = Vec<usize>;

    fn next(&mut self) -> Option<Vec<usize>> {
        let current = self.next.take()?;
        let count = current.len();
        // The last position that can still move right, those after it
        // following it; past the last subset of a number, the first of one
        // more.
        self.next = match (0..count)
            .rev()
            .find(|&position| current[position] < self.of - (count - position))
        {
            Some(moved) => {
                let mut following = current.clone();
                following[moved] += 1;
                for position in moved + 1..count {
                    following[position] = following[position - 1] + 1;
                }
                Some(following)
            }
            None => (count < self.of).then(|| (0..=count).collect()),
        };
        Some(current)
    }
}

/// The parameters a search moves together: those of launches that can run
/// in one call, or that a restriction or a shared parameter couples. The
/// group is its declaration: each parameter with its declared values and
/// whether they select a form. Its assignments are not held anywhere; the
/// search asks for the ones it measures, each one step from an assignment
/// it has ([`Group::steps`], [`Group::form_starts`],
/// [`Group::neighbours`]), and its domain says which of them the
/// declaration admits ([`Domain`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Group {
    pub launches: Vec<usize>,
    pub parameters: Vec<ParameterAddress>,
    /// Each parameter's declared values, in declaration order.
    pub values: Vec<Vec<u64>>,
    /// Which parameters' values select structurally different forms.
    pub forms: Vec<bool>,
}

impl Group {
    /// How many assignments the value lists declare: their product, which
    /// `constraint` can only reduce. A number alone; nothing is produced to
    /// count it.
    pub fn declared(&self) -> u128 {
        self.values
            .iter()
            .fold(1u128, |product, values| product.saturating_mul(values.len() as u128))
    }

    /// The group's assignment in `specialization`.
    pub fn assignment(&self, specialization: &NativeSpecialization) -> Vec<u64> {
        self.parameters
            .iter()
            .map(|address| address.value(specialization))
            .collect()
    }

    /// The values `assignment` gives the group's form parameters: the
    /// structural form it is an instance of.
    pub fn form(&self, assignment: &[u64]) -> Vec<u64> {
        assignment
            .iter()
            .zip(&self.forms)
            .filter(|(_, form)| **form)
            .map(|(value, _)| *value)
            .collect()
    }

    /// For one parameter, the assignments that move it alone from its value
    /// in `from`: toward lower declared values, nearest first, and toward
    /// higher ones, nearest first. The search takes the first of each that
    /// is admissible: the nearby change of that coordinate in each
    /// direction.
    pub fn steps(&self, from: &[u64], coordinate: usize) -> [Vec<Vec<u64>>; 2] {
        let moved = |value: u64| {
            let mut assignment = from.to_vec();
            assignment[coordinate] = value;
            assignment
        };
        let mut lower = self.values[coordinate]
            .iter()
            .copied()
            .filter(|value| *value < from[coordinate])
            .collect::<Vec<_>>();
        lower.sort_unstable_by(|left, right| right.cmp(left));
        let mut upper = self.values[coordinate]
            .iter()
            .copied()
            .filter(|value| *value > from[coordinate])
            .collect::<Vec<_>>();
        upper.sort_unstable();
        [
            lower.into_iter().map(moved).collect(),
            upper.into_iter().map(moved).collect(),
        ]
    }

    /// The forms one form parameter from `from`'s: each form parameter, in
    /// declaration order, and each of its other declared values, in
    /// declaration order. Their number is the sum of the form parameters'
    /// value counts, never the product: a form further off is reached from
    /// the form between, once that one leads. Each is the coordinate moved
    /// and its value; the configuration that represents the form is the
    /// domain's to give ([`Domain::nearest`]).
    pub fn form_starts<'g>(
        &'g self,
        from: &'g [u64],
    ) -> impl Iterator<Item = (usize, u64)> + 'g {
        (0..self.parameters.len())
            .filter(|coordinate| self.forms[*coordinate])
            .flat_map(move |coordinate| {
                self.values[coordinate]
                    .iter()
                    .filter(move |value| **value != from[coordinate])
                    .map(move |value| (coordinate, *value))
            })
    }

    /// The assignments of `from`'s form one parameter from it: each
    /// parameter that selects no form, in declaration order, at each of its
    /// other declared values, nearest first. One at a time.
    pub fn neighbours<'g>(&'g self, from: &'g [u64]) -> impl Iterator<Item = Vec<u64>> + 'g {
        (0..self.parameters.len())
            .filter(|coordinate| !self.forms[*coordinate])
            .flat_map(move |coordinate| {
                let [lower, upper] = self.steps(from, coordinate);
                // Nearest first, a lower value before the higher one as far.
                let mut moves = lower.into_iter().chain(upper).collect::<Vec<_>>();
                moves.sort_by_key(|assignment| {
                    (
                        assignment[coordinate].abs_diff(from[coordinate]),
                        assignment[coordinate],
                    )
                });
                moves
            })
    }
}

/// The partition of a declared domain: its independent groups, the
/// parameters that only choose which launch serves which rows, and the
/// launches each point can run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TuningPartition {
    pub groups: Vec<Group>,
    /// Entry parameters used solely to choose a launch's active row band,
    /// and each one's declared values.
    pub boundary: Vec<ParameterAddress>,
    pub boundary_values: Vec<Vec<u64>>,
    /// Which boundary parameters' values select structurally different
    /// forms, as against moving a row band's edge.
    pub boundary_forms: Vec<bool>,
    pub points: Vec<PlannedPoint>,
}

impl TuningPartition {
    /// The boundary's assignment in `specialization`.
    pub fn boundary_of(&self, specialization: &NativeSpecialization) -> Vec<u64> {
        self.boundary
            .iter()
            .map(|address| address.value(specialization))
            .collect()
    }

    /// The boundary assignments one parameter from `from`: each boundary
    /// parameter, in declaration order, at each of its other declared
    /// values. One at a time; their product is never produced.
    pub fn boundary_neighbours<'p>(
        &'p self,
        from: &'p [u64],
    ) -> impl Iterator<Item = Vec<u64>> + 'p {
        (0..self.boundary.len()).flat_map(move |coordinate| {
            self.boundary_values[coordinate]
                .iter()
                .filter(move |value| **value != from[coordinate])
                .map(move |value| {
                    let mut assignment = from.to_vec();
                    assignment[coordinate] = *value;
                    assignment
                })
        })
    }

    /// `base` with `parameters` at `values`, when the declaration admits
    /// that configuration as it stands; none when it does not. The checked
    /// declaration is the admissibility authority.
    pub fn place(
        implementation: &seismic_lang::checked::OnDevice,
        base: &NativeSpecialization,
        parameters: &[ParameterAddress],
        values: &[u64],
    ) -> Result<Option<NativeSpecialization>, PlanError> {
        if parameters.len() != values.len() {
            return Err(PlanError::Choice);
        }
        let placed = parameters
            .iter()
            .zip(values)
            .fold(base.clone(), |placed, (address, value)| address.set(placed, *value));
        match implementation.validate(&placed) {
            Ok(()) => Ok(Some(placed)),
            Err(NativeSpecializationError::Inadmissible) => Ok(None),
            Err(error) => Err(PlanError::Declaration(error)),
        }
    }

    /// The next at most `limit` assignments changing every one of
    /// `parameters` that the declaration admits with every other parameter
    /// as `base` has it, after `after` ([`Domain::admissible`]): the
    /// declaration's own walk of its admissible configurations
    /// ([`NativeImplementation::walk_admissible_moving`]), which does not
    /// extend a prefix its restrictions already exclude and resumes past
    /// `after` without visiting what precedes it, so the work follows what
    /// they leave open up to the batch, not the declared product. Each
    /// assignment yielded is one [`Self::place`] admits.
    pub fn admissible(
        implementation: &seismic_lang::checked::OnDevice,
        base: &NativeSpecialization,
        parameters: &[ParameterAddress],
        after: Option<&[u64]>,
        limit: usize,
    ) -> Result<Vec<Vec<u64>>, PlanError> {
        let mut admitted = Vec::new();
        if limit == 0 {
            return Ok(admitted);
        }
        let moved = parameters.iter().map(ParameterAddress::site).collect::<Vec<_>>();
        implementation
            .walk_admissible_moving(base, &moved, after, || true, |configuration| {
                admitted.push(parameters.iter().map(|address| address.value(configuration)).collect());
                admitted.len() < limit
            })
            .map_err(PlanError::Declaration)?;
        Ok(admitted)
    }

    /// The admissible configuration that has `parameters` at `values`
    /// nearest `base`; none when no configuration has them.
    ///
    /// Nearest is defined, not chosen: of the admissible configurations
    /// with those values, the one that differs from `base` in the fewest
    /// other parameters; of those, the one whose changed parameters moved
    /// the fewest steps along their declared values in numeric order
    /// ([`distance`]); of those, the one that changes the parameters
    /// declared earliest, at their earliest declared values. So `base` so
    /// changed is its own nearest when it is admissible, and a change that
    /// needs another (a form that needs another launch's tile, a boundary a
    /// guard ties to a code parameter) moves that other and nothing else.
    ///
    /// A parameter no violated restriction couples to the change is never
    /// among the fewest: with it put back as `base` has it the
    /// configuration is still admissible. Only the coupled parameters are
    /// therefore tried, one changed, then two, to the first number that
    /// admits any: the work is the size of the restrictions the change
    /// violates, not of the domain.
    pub fn nearest(
        implementation: &seismic_lang::checked::OnDevice,
        base: &NativeSpecialization,
        parameters: &[ParameterAddress],
        values: &[u64],
    ) -> Result<Option<NativeSpecialization>, PlanError> {
        if let Some(placed) = Self::place(implementation, base, parameters, values)? {
            return Ok(Some(placed));
        }
        let fixed = parameters
            .iter()
            .zip(values)
            .fold(base.clone(), |fixed, (address, value)| address.set(fixed, *value));
        let mut narrowed = implementation.implementation().clone();
        narrowed.constraint = match implementation
            .constraint
            .as_ref()
            .map(|condition| conditioned(condition, &fixed, parameters))
        {
            Some(Err(false)) => return Ok(None),
            Some(Ok(condition)) => Some(condition),
            Some(Err(true)) | None => None,
        };
        for parameter in &mut narrowed.params {
            let address = entry_address(parameter);
            if parameters.contains(&address) {
                parameter.values = vec![address.value(&fixed)];
            }
        }
        for (ordinal, launch) in narrowed.launches.iter_mut().enumerate() {
            for parameter in &mut launch.params {
                let address = local_address(ordinal, parameter);
                if parameters.contains(&address) {
                    parameter.values = vec![address.value(&fixed)];
                }
            }
        }
        let mut parts = Vec::new();
        if let Some(condition) = &narrowed.constraint {
            constraint_parts(condition, &mut parts);
        }
        // The parameters the violated restrictions leave free: every other
        // is held at one value.
        let coupled = restricted(&narrowed, &fixed, &parts);
        let free = coupled
            .params
            .iter()
            .map(entry_address)
            .chain(coupled.launches.iter().enumerate().flat_map(|(ordinal, launch)| {
                launch
                    .params
                    .iter()
                    .map(move |parameter| local_address(ordinal, parameter))
            }))
            .filter(|address| declared_values(&coupled, address).len() > 1)
            .map(|address| {
                let values = declared_values(implementation, &address);
                (address, values)
            })
            .collect::<Vec<_>>();
        // Each set of free parameters changed, nearest first, walked by the
        // declaration's own walk of what it admits changing exactly that
        // set ([`NativeImplementation::walk_admissible_moving`]), in the
        // order of the tie-break: a set of one more changed parameter is
        // farther than any change of fewer, so the first number that
        // admits any decides.
        let mut nearest = None::<((usize, usize), NativeSpecialization)>;
        for moved in Subsets::nearest_first(free.len()) {
            if nearest.as_ref().is_some_and(|((changed, _), _)| *changed < moved.len()) {
                break;
            }
            let addresses = moved.iter().map(|position| &free[*position].0).collect::<Vec<_>>();
            let sites = addresses.iter().map(|address| address.site()).collect::<Vec<_>>();
            implementation
                .walk_admissible_moving(&fixed, &sites, None, || true, |admitted| {
                    let candidate = addresses.iter().fold(fixed.clone(), |candidate, address| {
                        address.set(candidate, address.value(admitted))
                    });
                    let distance = distance(&free, &fixed, &candidate);
                    if nearest.as_ref().is_none_or(|(least, _)| distance < *least) {
                        nearest = Some((distance, candidate));
                    }
                    true
                })
                .map_err(PlanError::Declaration)?;
        }
        Ok(nearest.map(|(_, nearest)| nearest))
    }

    /// Every parameter the plan moves with its value in a configuration
    /// that has each group at its assignment in `groups` and the boundary
    /// at `boundary`: what a whole configuration the groups' choices
    /// generate is placed by ([`Domain::place`]), which remains the
    /// admissibility authority.
    pub fn assembled(
        &self,
        groups: &[Vec<u64>],
        boundary: &[u64],
    ) -> (Vec<ParameterAddress>, Vec<u64>) {
        self.boundary
            .iter()
            .cloned()
            .zip(boundary.iter().copied())
            .chain(self.groups.iter().zip(groups).flat_map(|(group, assignment)| {
                group.parameters.iter().cloned().zip(assignment.iter().copied())
            }))
            .unzip()
    }
}

/// The plan of an implementation whose source is formed whole: one group
/// of every launch and each of `parameters` (an entry parameter's name,
/// declared values and whether they select a form), and no boundary. Such
/// a source receives every entry parameter, so none is known to choose
/// only which launch serves which rows, and none to belong to one launch
/// alone: the whole program is what a change of any of them changes.
pub fn whole(
    parameters: &[(String, Vec<u64>, bool)],
    launches: usize,
    points: Vec<PlannedPoint>,
) -> TuningPartition {
    TuningPartition {
        groups: vec![Group {
            launches: (0..launches).collect(),
            parameters: parameters
                .iter()
                .map(|(name, _, _)| ParameterAddress::Entry(name.clone()))
                .collect(),
            values: parameters.iter().map(|(_, values, _)| values.clone()).collect(),
            forms: parameters.iter().map(|(_, _, form)| *form).collect(),
        }],
        boundary: Vec::new(),
        boundary_values: Vec::new(),
        boundary_forms: Vec::new(),
        points,
    }
}

/// One point as planned: the launches that can run there, each under some
/// assignment of the parameters its condition reads.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlannedPoint {
    pub label: String,
    pub active: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanError {
    Declaration(NativeSpecializationError),
    Choice,
    Evaluation {
        point: String,
        launch: usize,
        error: NativeEvalError,
    },
}

fn entry_address(parameter: &NativeParameter) -> ParameterAddress {
    ParameterAddress::Entry(parameter.name.clone())
}

fn local_address(launch: usize, parameter: &NativeParameter) -> ParameterAddress {
    ParameterAddress::Launch {
        ordinal: launch,
        name: parameter.name.clone(),
    }
}

fn root(parents: &mut [usize], index: usize) -> usize {
    if parents[index] != index {
        parents[index] = root(parents, parents[index]);
    }
    parents[index]
}

fn union(parents: &mut [usize], left: usize, right: usize) {
    let left = root(parents, left);
    let right = root(parents, right);
    parents[right] = left;
}

/// An `and` separates independent restrictions. Both arms of `or` must be
/// considered together because either arm can admit a combination that the
/// other excludes.
fn constraint_parts(condition: &NativeCondition, parts: &mut Vec<Vec<String>>) {
    match condition {
        NativeCondition::And(left, right) => {
            constraint_parts(left, parts);
            constraint_parts(right, parts);
        }
        other => {
            let mut names = Vec::new();
            other.parameters(&mut names);
            parts.push(names);
        }
    }
}

/// Launch-selection coordinates are boundaries even when selecting a form
/// changes scratch or constrains that form's local code parameters. Those
/// restrictions are conditioned on the boundary, not Cartesian group edges.
fn boundary_parameters(implementation: &NativeImplementation) -> Vec<ParameterAddress> {
    let mut conditions = Vec::new();
    let mut geometry = Vec::new();
    for launch in &implementation.launches {
        if let Some(condition) = &launch.when {
            condition.parameters(&mut conditions);
        }
        geometry.extend(launch.reads.iter().cloned());
        for expression in launch.groups.iter().chain(&launch.group_extent) {
            expression.parameters(&mut geometry);
        }
        launch.shared_bytes.parameters(&mut geometry);
    }
    if let Some(repeat) = &implementation.repeat {
        repeat.count.parameters(&mut geometry);
    }
    implementation
        .params
        .iter()
        .filter(|parameter| {
            conditions.contains(&parameter.name) && !geometry.contains(&parameter.name)
        })
        .map(entry_address)
        .collect()
}

/// Evaluate guards using the values `fixed` gives the entry parameters
/// among `pinned`, and its statics, while preserving unresolved local
/// restrictions. Short-circuiting removes inactive form constraints.
fn conditioned(
    condition: &NativeCondition,
    fixed: &NativeSpecialization,
    pinned: &[ParameterAddress],
) -> Result<NativeCondition, bool> {
    let parameter = |name: &str| {
        pinned.iter().find_map(|address| match address {
            ParameterAddress::Entry(key) if key == name => Some(address.value(fixed)),
            _ => None,
        })
    };
    match condition {
        NativeCondition::Compare { .. } => condition
            .holds(&|name| fixed.static_value(name), &parameter)
            .map_err(|_| ())
            .map_or_else(|_| Ok(condition.clone()), Err),
        NativeCondition::And(left, right) => match (
            conditioned(left, fixed, pinned),
            conditioned(right, fixed, pinned),
        ) {
            (Err(false), _) | (_, Err(false)) => Err(false),
            (Err(true), other) | (other, Err(true)) => other,
            (Ok(left), Ok(right)) => Ok(NativeCondition::And(Box::new(left), Box::new(right))),
        },
        NativeCondition::Or(left, right) => match (
            conditioned(left, fixed, pinned),
            conditioned(right, fixed, pinned),
        ) {
            (Err(true), _) | (_, Err(true)) => Err(true),
            (Err(false), other) | (other, Err(false)) => other,
            (Ok(left), Ok(right)) => Ok(NativeCondition::Or(Box::new(left), Box::new(right))),
        },
    }
}

/// `implementation` with every parameter that the restrictions violated at
/// `fixed` do not couple held at its value there. `parts` are the
/// independent restrictions of `where`: parameters one of them reads are
/// coupled, transitively. A restriction of the result reads either only
/// free parameters, and holds as it does in the whole domain, or only held
/// ones, and holds as it does at `fixed`.
fn restricted(
    implementation: &NativeImplementation,
    fixed: &NativeSpecialization,
    parts: &[Vec<String>],
) -> NativeImplementation {
    // The names restrictions couple to the violation. A name may be
    // several launches' parameters: a restriction couples them all.
    let mut reached = BTreeSet::<String>::new();
    if let Some(condition) = &implementation.constraint {
        let mut conjuncts = Vec::new();
        condition.conjuncts(&mut conjuncts);
        for conjunct in conjuncts {
            if !conjunct
                .holds(&|name| fixed.static_value(name), &|name| fixed.param(name))
                .unwrap_or(false)
            {
                let mut names = Vec::new();
                conjunct.parameters(&mut names);
                reached.extend(names);
            }
        }
    }
    loop {
        let before = reached.len();
        for part in parts {
            if part.iter().any(|name| reached.contains(name)) {
                reached.extend(part.iter().cloned());
            }
        }
        if reached.len() == before {
            break;
        }
    }
    let mut restricted = implementation.clone();
    for parameter in &mut restricted.params {
        let address = entry_address(parameter);
        if !reached.contains(address.name()) {
            parameter.values = vec![address.value(fixed)];
        }
    }
    for (ordinal, launch) in restricted.launches.iter_mut().enumerate() {
        for parameter in &mut launch.params {
            let address = local_address(ordinal, parameter);
            if !reached.contains(address.name()) {
                parameter.values = vec![address.value(fixed)];
            }
        }
    }
    restricted
}

/// The parameter a name in `where` is, as the declaration's validation
/// resolves it: the entry's, else the one launch's that declares it.
fn restricted_address(implementation: &NativeImplementation, name: &str) -> Option<ParameterAddress> {
    if implementation
        .params
        .iter()
        .any(|parameter| parameter.name == name)
    {
        return Some(ParameterAddress::Entry(name.to_owned()));
    }
    let mut owners = implementation
        .launches
        .iter()
        .enumerate()
        .filter(|(_, launch)| launch.params.iter().any(|parameter| parameter.name == name))
        .map(|(ordinal, _)| ordinal);
    let ordinal = owners.next()?;
    owners.next().is_none().then(|| ParameterAddress::Launch {
        ordinal,
        name: name.to_owned(),
    })
}

/// The declared values of the parameter at `address`.
fn declared_values<'i>(
    implementation: &'i NativeImplementation,
    address: &ParameterAddress,
) -> &'i [u64] {
    let parameters = match address {
        ParameterAddress::Entry(_) => &implementation.params,
        ParameterAddress::Launch { ordinal, .. } => &implementation.launches[*ordinal].params,
    };
    &parameters
        .iter()
        .find(|parameter| parameter.name == address.name())
        .expect("the address is of a declared parameter")
        .values
}

/// Partition the declared domain. The checked declaration gives launch-local
/// ownership; an entry parameter belongs to every launch whose geometry or
/// condition reads it. An otherwise unowned entry parameter conservatively
/// couples all launches unless it is a condition-only boundary parameter.
///
/// Which launches can run at a point, and which of them in one call, is
/// read from their conditions: a condition the point's dimensions decide is
/// decided; one that reads parameters holds if some assignment of the
/// parameters it reads satisfies it and is not excluded by the restrictions
/// `where` puts on those same parameters. Two launches are searched
/// together when their conditions can hold at one point at once. Only the
/// parameters conditions read are assigned for this, a launch or a pair at
/// a time; the domain's other parameters are never assigned at all.
pub fn partition(
    implementation: &seismic_lang::checked::OnDevice,
    statics: &NativeSpecialization,
    points: &[PointShape],
) -> Result<TuningPartition, PlanError> {
    // The declaration is admissible somewhere, and its statics complete.
    implementation
        .admits(statics)
        .map_err(PlanError::Declaration)?;
    let mut geometry_reads = Vec::with_capacity(implementation.launches.len());
    let mut condition_reads = Vec::with_capacity(implementation.launches.len());
    for launch in &implementation.launches {
        let mut geometry = launch.reads.clone();
        for expression in launch.groups.iter().chain(&launch.group_extent) {
            expression.parameters(&mut geometry);
        }
        launch.shared_bytes.parameters(&mut geometry);
        let mut condition = Vec::new();
        if let Some(when) = &launch.when {
            when.parameters(&mut condition);
        }
        geometry_reads.push(geometry);
        condition_reads.push(condition);
    }
    // How often a repeated launch is dispatched is part of its geometry.
    if let Some(repeat) = &implementation.repeat {
        for geometry in &mut geometry_reads[repeat.first..repeat.first + repeat.launches] {
            repeat.count.parameters(geometry);
        }
    }
    let boundary = boundary_parameters(implementation);
    let mut owners = BTreeMap::<ParameterAddress, Vec<usize>>::new();
    for parameter in &implementation.params {
        let address = entry_address(parameter);
        if boundary.contains(&address) {
            continue;
        }
        let mut reads = (0..implementation.launches.len())
            .filter(|&launch| {
                geometry_reads[launch].contains(&parameter.name)
                    || condition_reads[launch].contains(&parameter.name)
            })
            .collect::<Vec<_>>();
        if reads.is_empty() {
            reads = (0..implementation.launches.len()).collect();
        }
        owners.insert(address, reads);
    }
    for (launch, declaration) in implementation.launches.iter().enumerate() {
        for parameter in &declaration.params {
            owners.insert(local_address(launch, parameter), vec![launch]);
        }
    }
    let tuned = (0..implementation.launches.len())
        .filter(|launch| owners.values().any(|launches| launches.contains(launch)))
        .collect::<BTreeSet<_>>();
    let mut parents = (0..implementation.launches.len()).collect::<Vec<_>>();
    for launches in owners.values() {
        for pair in launches.windows(2) {
            union(&mut parents, pair[0], pair[1]);
        }
    }
    let mut conjuncts = Vec::new();
    if let Some(constraint) = &implementation.constraint {
        constraint.conjuncts(&mut conjuncts);
        let mut parts = Vec::new();
        constraint_parts(constraint, &mut parts);
        for names in parts {
            let launches = owners
                .iter()
                .filter(|(address, _)| names.iter().any(|name| name == address.name()))
                .flat_map(|(_, launches)| launches.iter().copied())
                .collect::<BTreeSet<_>>();
            let mut launches = launches.into_iter();
            if let Some(first) = launches.next() {
                for launch in launches {
                    union(&mut parents, first, launch);
                }
            }
        }
    }
    // A name a launch's condition reads resolves as its evaluation does:
    // the launch's own parameter first, then the entry's.
    let resolve = |ordinal: usize, name: &str| {
        let local = implementation.launches[ordinal]
            .params
            .iter()
            .any(|parameter| parameter.name == name);
        if local {
            Some(ParameterAddress::Launch {
                ordinal,
                name: name.to_owned(),
            })
        } else {
            implementation
                .params
                .iter()
                .any(|parameter| parameter.name == name)
                .then(|| ParameterAddress::Entry(name.to_owned()))
        }
    };
    // Whether the conditions of `launches` can hold together at `point`:
    // under some assignment of the parameters they read that `where` does
    // not exclude by those parameters alone.
    let together = |point: &PointShape, launches: &[usize]| -> Result<bool, PlanError> {
        let dimension = |name: &str| {
            point
                .dimensions
                .get(name)
                .copied()
                .or_else(|| statics.static_value(name))
        };
        let mut read = Vec::<ParameterAddress>::new();
        for &ordinal in launches {
            for address in condition_reads[ordinal]
                .iter()
                .filter_map(|name| resolve(ordinal, name))
            {
                if !read.contains(&address) {
                    read.push(address);
                }
            }
        }
        let mut undecided = None;
        for assignment in Assignments::of(
            read.iter()
                .map(|address| declared_values(implementation, address))
                .collect(),
        ) {
            let valued = |address: &ParameterAddress| {
                read.iter()
                    .position(|read| read == address)
                    .map(|position| assignment[position])
            };
            let excluded = conjuncts.iter().any(|conjunct| {
                conjunct.decided(&|name| statics.static_value(name), &|name| {
                    restricted_address(implementation, name)
                        .as_ref()
                        .and_then(valued)
                }) == Some(false)
            });
            if excluded {
                continue;
            }
            let mut holds = true;
            for &ordinal in launches {
                let Some(when) = &implementation.launches[ordinal].when else {
                    continue;
                };
                let parameter = |name: &str| resolve(ordinal, name).as_ref().and_then(valued);
                match when.holds(&dimension, &parameter) {
                    Ok(true) => {}
                    Ok(false) => {
                        holds = false;
                        break;
                    }
                    // This assignment cannot say; another may.
                    Err(error) => {
                        undecided.get_or_insert(PlanError::Evaluation {
                            point: point.label.clone(),
                            launch: ordinal,
                            error,
                        });
                        holds = false;
                        break;
                    }
                }
            }
            if holds {
                return Ok(true);
            }
        }
        undecided.map_or(Ok(false), Err)
    };
    let mut measured = BTreeSet::new();
    let mut planned = Vec::with_capacity(points.len());
    for point in points {
        let mut active = Vec::new();
        for ordinal in 0..implementation.launches.len() {
            if together(point, &[ordinal])? {
                active.push(ordinal);
                if tuned.contains(&ordinal) {
                    measured.insert(ordinal);
                }
            }
        }
        let tuned_active = active
            .iter()
            .copied()
            .filter(|ordinal| tuned.contains(ordinal))
            .collect::<Vec<_>>();
        for (position, &left) in tuned_active.iter().enumerate() {
            for &right in &tuned_active[position + 1..] {
                if root(&mut parents, left) != root(&mut parents, right)
                    && together(point, &[left, right])?
                {
                    union(&mut parents, left, right);
                }
            }
        }
        planned.push(PlannedPoint {
            label: point.label.clone(),
            active,
        });
    }
    let mut components = BTreeMap::<usize, Vec<usize>>::new();
    for launch in measured {
        components
            .entry(root(&mut parents, launch))
            .or_default()
            .push(launch);
    }
    // A bounded workload need not reach every declared launch. Unserved
    // launches keep their declared defaults: there is no measurement from
    // which to choose a different configuration for their parameters, and
    // including them in a served launch's group would inflate the group with
    // inert axes. Served launches coupled by shared parameters or `where`
    // restrictions stay in one group.
    let mut groups = components
        .into_values()
        .map(|launches| {
            let parameters = owners
                .iter()
                .filter(|(_, owned)| owned.iter().any(|launch| launches.contains(launch)))
                .map(|(address, _)| address.clone())
                .collect::<Vec<_>>();
            Group {
                values: parameters
                    .iter()
                    .map(|address| declared_values(implementation, address).to_vec())
                    .collect(),
                forms: parameters
                    .iter()
                    .map(|address| match address {
                        ParameterAddress::Entry(name) => implementation
                            .params
                            .iter()
                            .any(|parameter| parameter.form && &parameter.name == name),
                        ParameterAddress::Launch { .. } => false,
                    })
                    .collect(),
                launches,
                parameters,
            }
        })
        .collect::<Vec<_>>();
    groups.sort_by_key(|group| group.launches[0]);
    Ok(TuningPartition {
        groups,
        boundary_values: boundary
            .iter()
            .map(|address| declared_values(implementation, address).to_vec())
            .collect(),
        boundary_forms: boundary
            .iter()
            .map(|address| {
                implementation
                    .params
                    .iter()
                    .any(|parameter| parameter.form && parameter.name == address.name())
            })
            .collect(),
        boundary,
        points: planned,
    })
}
