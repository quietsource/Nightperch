//! Row ranges: one tuning identity per range of the rows an entry serves.
//!
//! A unit's choice applies at every row count its launches take, which loses
//! wherever forms compete across row counts: a GEMV form against a matrix
//! form, each best at one end. [`Ranged`] splits the unit, and is the only
//! thing that does: its bindings carry the range, its points are the range's
//! rows, and a launch belongs to the unit whose range holds its rows. A case
//! that reads its range to choose its search's starts (attention's mix) is
//! handed it ([`EntryTuning::search_starts`]). The ranges are a partition of
//! the rows the entry serves ([`row_ranges`]), cut where its declaration
//! says the code a row count runs differs and, on a backend where a unit
//! forms no program, between every two rows the case is measured at
//! ([`row_cuts`]), each side holding rows the case is measured at; the
//! graph binds each range's kernel by its node's rows
//! ([`RangedKernels`](crate::native::RangedKernels)), whatever the cuts.
//!
//! A range's search is of what its rows can run and nothing else. Its
//! points are rows of the range, and Seismic's search measures a point once
//! for all the configurations that run the same launches with the same
//! values there (`seismic::LaunchKey`), compares two configurations over
//! the points that tell them apart, and keeps at its default every
//! parameter that only launches no point activates read. So a parameter no
//! launch of the range reads changes nothing its search measures and is no
//! part of its record's key, and a unit cut in two is measured no more than
//! whole: a point's measurements are those of the configurations that
//! differ there, whichever range the point lies in. A configuration is
//! placed, admitted and sampled a first round at every point that tells it
//! from the served choice, in one range or many. What the cut changes is
//! which of them take the further rounds that resolve a lead: whole, a
//! configuration ahead over the points' weighted sum takes them at every
//! point, those it trails at among them, and one behind over the sum takes
//! none, those it leads at among them; cut, a configuration takes them at
//! the points it leads at and nowhere else, which is the work that finds a
//! point's own best. What a range adds is a unit: a canonical program, a
//! record and a kernel of its own. Where a specialization forms a program
//! (`BackendName::specializations_form_programs`), that is why nothing but
//! the declaration cuts. Where it forms none (the CPU), a unit costs no
//! formation and neighbouring ranges of one choice are one kernel
//! (`Specializer::tuned_ranges`), so every measured row count is a range
//! and takes the configuration that is best there: a CPU projection's best
//! tier flips with its rows at row counts that follow its shape and the
//! machine, which no declaration states (a Q4_K 10752x2048 projection on
//! an AMX host, relative to the base tier at 8, 16, 32, 64 and 512 rows:
//! the AMX tier 1.538, 1.312, 1.066, 0.802 and 0.645, the VNNI tier 1.113,
//! 1.072, 0.835, 0.738 and 0.697).

use std::collections::BTreeMap;
use std::ops::Range;

use super::*;
use perchcore_kernels::constants::VERIFY_ROWS;
use seismic::{NativeCondition, NativeImplementation, NativeNatExpr};

/// Every row count: the rows of an entry whose launches take any.
pub(crate) const EVERY_ROW: Range<u64> = 1..u64::MAX;

/// The smallest contiguous range covering both `left` and `right`.
pub(crate) fn union_range(left: Range<u64>, right: Range<u64>) -> Range<u64> {
    left.start.min(right.start)..left.end.max(right.end)
}

/// The intersection of `left` and `right`, or `None` when they are disjoint.
pub(crate) fn intersect_range(left: Range<u64>, right: Range<u64>) -> Option<Range<u64>> {
    let start = left.start.max(right.start);
    let end = left.end.min(right.end);
    (start < end).then_some(start..end)
}

/// Narrow `entry_served` to `caller_served` when their intersection is
/// non-empty; otherwise retain `entry_served` so entries whose own regime lies
/// outside the caller's bound (such as grouped MoE on a decode-only drafter)
/// keep a valid non-empty range.
pub(crate) fn narrow_served(entry_served: Range<u64>, caller_served: Range<u64>) -> Range<u64> {
    intersect_range(entry_served.clone(), caller_served).unwrap_or(entry_served)
}

/// Where `implementation`'s choice can differ by its rows (`row_dim`, e.g.
/// `"M"` or `"O"`) over `served` at the unit's `statics`, between the rows
/// `points` it is measured at, as its declaration states it:
///
/// - between two neighbouring points that can run different launches or
///   size different scratch buffers ([`Declared::reach`]), the first row
///   count past the lower one that differs from it ([`reach_cuts`]). What a
///   row count can run is read over every value the statics admit of the
///   parameters its conditions read: a dense Metal projection's batch
///   launch (`M >= BATCH_FROM and M <= 16`) cannot run below the least
///   `BATCH_FROM` and its row GEMV (`M < BATCH_FROM`) cannot from the
///   greatest on, so both are cuts, while between them the search places
///   the flip itself, within one range;
/// - within the decode rows, each row count at which a launch that runs on
///   both sides of it groups its configurations differently by the grid
///   they dispatch ([`tile_cuts`]): a parameter that tiles the rows
///   (`ceil_div(M, TOKENS)`) cuts past each of its values.
///
/// Where a specialization forms a program
/// (`BackendName::specializations_form_programs`), nothing else cuts. Two
/// neighbouring points that can run the same launches with the same buffers
/// have the same parameters to choose, of the same values (`where` reads no
/// rows), so they are one range's; the graph's row classes are no cut of
/// their own, since a node binds its kernel by its rows under any
/// partition. Where it forms none, two neighbouring points the declaration
/// does not part are parted past the lower one ([`point_cuts`]): each
/// measured row count is a range of its own.
pub(crate) fn row_cuts(
    implementation: &seismic::OnDevice,
    statics: &NativeSpecialization,
    row_dim: &str,
    served: &Range<u64>,
    points: &[u64],
) -> Vec<u64> {
    let declared = Declared::of(implementation, statics, row_dim);
    let mut held = points
        .iter()
        .copied()
        .filter(|point| served.contains(point))
        .collect::<Vec<_>>();
    held.sort_unstable();
    held.dedup();
    let mut cuts = reach_cuts(&held, |row| declared.reach(row));
    let tiled = served.start + 1..served.end.min(VERIFY_ROWS + 2);
    for (ordinal, launch) in implementation.launches.iter().enumerate() {
        for axis in &launch.groups {
            let Some((names, assignments)) = declared.tiled(ordinal, axis) else {
                continue;
            };
            cuts.extend(tile_cuts(
                tiled.clone(),
                |row| declared.can_hold(launch.when.as_ref(), Some(ordinal), row),
                |row| tiling(axis, &names, &assignments, row_dim, row, statics),
            ));
        }
    }
    if !implementation.backend.specializations_form_programs() {
        cuts.extend(point_cuts(&held, &cuts));
    }
    cuts.sort_unstable();
    cuts.dedup();
    if !cuts.is_empty() && held.len() > 1 {
        let ranges = row_ranges(served.clone(), &cuts, &held);
        let range_rows: Vec<Vec<u64>> = ranges
            .iter()
            .map(|range| {
                held.iter()
                    .copied()
                    .filter(|row| range.contains(row))
                    .collect()
            })
            .collect();
        let tunable: Vec<bool> = range_rows
            .iter()
            .map(|rows| rows.iter().any(|&row| declared.has_tunable_choice(row)))
            .collect();
        let legal_differs: Vec<bool> = range_rows
            .windows(2)
            .map(|pair| declared.legal_configs_differ(&pair[0], &pair[1]))
            .collect();
        cuts = prune_untunable_cuts(&ranges, &tunable, &legal_differs);
    }
    cuts
}

/// Retain cuts that either separate ranges whose legal configuration set
/// differs (`legal_differs[index - 1] == true`) or separate two tunable ranges
/// within a segment of identical legality. Within each segment bounded by
/// legality-changing cuts, any range with at most one reachable configuration
/// (`!tunable[i]`) is merged with an adjacent range in the same segment
/// (forward when a later tunable range exists in the segment, else backward)
/// so it never spawns a dead `Census`-only tuning unit.
fn prune_untunable_cuts(
    ranges: &[Range<u64>],
    tunable: &[bool],
    legal_differs: &[bool],
) -> Vec<u64> {
    debug_assert_eq!(ranges.len(), tunable.len());
    debug_assert_eq!(ranges.len().saturating_sub(1), legal_differs.len());
    let mut kept = Vec::new();
    let mut seg_start = 0;
    while seg_start < ranges.len() {
        let mut seg_end = seg_start + 1;
        while seg_end < ranges.len() && !legal_differs[seg_end - 1] {
            seg_end += 1;
        }
        for index in (seg_start + 1)..seg_end {
            if tunable[index - 1] && tunable[index..seg_end].iter().any(|&is_tunable| is_tunable) {
                kept.push(ranges[index].start);
            }
        }
        if seg_end < ranges.len() {
            kept.push(ranges[seg_end].start);
        }
        seg_start = seg_end;
    }
    kept
}

/// Between each two neighbours of `held` (the measured rows, ascending)
/// that none of `cuts` parts, the first row past the lower one: with
/// `cuts`, every measured row count then lies in a range of its own. The
/// rows between two points go with the upper one, the point that times
/// them: a launch is represented at the least measured row count that
/// holds its rows ([`EntryTuning::invocation_rows`]), so the kernel that
/// serves a row count is the one tuned at the point its launches weigh.
/// The rows past the highest point stay with it, and those below the
/// lowest with the lowest.
fn point_cuts(held: &[u64], cuts: &[u64]) -> Vec<u64> {
    held.windows(2)
        .filter(|pair| !cuts.iter().any(|cut| pair[0] < *cut && *cut <= pair[1]))
        .map(|pair| pair[0] + 1)
        .collect()
}

/// Between each two neighbours of `held` (the measured rows, ascending)
/// whose `reach` differs, the first row past the lower one whose reach
/// differs from the lower one's. Neighbours of one reach are not cut,
/// whatever the rows between them run: no point measures those.
fn reach_cuts<R: PartialEq>(held: &[u64], reach: impl Fn(u64) -> R) -> Vec<u64> {
    held.windows(2)
        .filter_map(|pair| {
            let below = reach(pair[0]);
            (reach(pair[1]) != below).then(|| {
                (pair[0] + 1..=pair[1])
                    .find(|&row| reach(row) != below)
                    .expect("the upper point's reach differs")
            })
        })
        .collect()
}

/// The rows of `rows` at which a launch that `runs` at the row and at the
/// one below it groups its configurations differently by the grid axis
/// they dispatch (`tiling`: [`tiling`] of [`Declared::tiled`]). A
/// verification's rows are few, and at each tile value's own row count that
/// value fills its tile where the others leave theirs part empty, so each
/// value is the best somewhere only there: one row cannot be tiled, so
/// every configuration dispatches one grid, and from two rows on the tiles
/// part them. A prefill's rows fill every tile but their last, so `rows`
/// are the decode rows'.
fn tile_cuts(rows: Range<u64>, runs: impl Fn(u64) -> bool, tiling: impl Fn(u64) -> Vec<usize>) -> Vec<u64> {
    rows.filter(|&row| runs(row - 1) && runs(row) && tiling(row - 1) != tiling(row))
        .collect()
}

/// An implementation's declaration at a unit's statics: the values the
/// statics admit of each entry and launch parameter, and with them what a row
/// count can run and whether it has more than one reachable configuration.
struct Declared<'a> {
    implementation: &'a NativeImplementation,
    statics: &'a NativeSpecialization,
    row_dim: &'a str,
    /// Each entry parameter's admitted values ([`admitted`]), by its name.
    admitted: BTreeMap<&'a str, Vec<u64>>,
    /// Each launch's scoped parameters' admitted values, by launch ordinal.
    launch_admitted: Vec<BTreeMap<&'a str, Vec<u64>>>,
    /// Entry parameters not referenced by any launch or scratch declaration
    /// (conservatively assumed read by kernel source directly).
    ownerless_entry_params: Vec<&'a str>,
}

impl<'a> Declared<'a> {
    fn of(
        implementation: &'a NativeImplementation,
        statics: &'a NativeSpecialization,
        row_dim: &'a str,
    ) -> Self {
        let mut conjuncts = Vec::new();
        if let Some(constraint) = &implementation.constraint {
            constraint.conjuncts(&mut conjuncts);
        }
        let mut admitted_map: BTreeMap<&'a str, Vec<u64>> = implementation
            .params
            .iter()
            .map(|parameter| {
                (
                    parameter.name.as_str(),
                    admitted(&parameter.name, &parameter.values, &conjuncts, statics),
                )
            })
            .collect();
        // Propagate singleton entry parameters to a fixed point so chained
        // `where` implications (e.g. `TALL == 0` forcing `PACK == 0`) narrow
        // dependent domains.
        loop {
            let mut changed = false;
            let singletons: BTreeMap<&'a str, u64> = admitted_map
                .iter()
                .filter_map(|(&name, values)| (values.len() == 1).then_some((name, values[0])))
                .collect();
            for parameter in &implementation.params {
                let name = parameter.name.as_str();
                if admitted_map[name].len() <= 1 {
                    continue;
                }
                let narrowed = admitted_with_known(
                    name,
                    &admitted_map[name],
                    &conjuncts,
                    statics,
                    &singletons,
                );
                if narrowed.len() < admitted_map[name].len() {
                    admitted_map.insert(name, narrowed);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let singletons: BTreeMap<&'a str, u64> = admitted_map
            .iter()
            .filter_map(|(&name, values)| (values.len() == 1).then_some((name, values[0])))
            .collect();
        let launch_admitted = implementation
            .launches
            .iter()
            .map(|launch| {
                launch
                    .params
                    .iter()
                    .map(|parameter| {
                        (
                            parameter.name.as_str(),
                            admitted_with_known(
                                &parameter.name,
                                &parameter.values,
                                &conjuncts,
                                statics,
                                &singletons,
                            ),
                        )
                    })
                    .collect()
            })
            .collect();
        let ownerless_entry_params = implementation
            .params
            .iter()
            .filter_map(|parameter| {
                let name = parameter.name.as_str();
                let owned_by_launch = implementation
                    .launches
                    .iter()
                    .any(|launch| launch.parameters().iter().any(|p| p == name));
                let owned_by_scratch = implementation.scratch.iter().any(|scratch| {
                    let mut names = Vec::new();
                    scratch.bytes.parameters(&mut names);
                    if let Some(when) = &scratch.when {
                        when.parameters(&mut names);
                    }
                    names.iter().any(|p| p == name)
                });
                (!owned_by_launch && !owned_by_scratch).then_some(name)
            })
            .collect();
        Self {
            implementation,
            statics,
            row_dim,
            admitted: admitted_map,
            launch_admitted,
            ownerless_entry_params,
        }
    }

    /// The values parameter `name` can take as launch `launch` reads it
    /// (none: as a scratch buffer does): the launch's own parameter of the
    /// name, else the entry's.
    fn values(&self, launch: Option<usize>, name: &str) -> Option<&[u64]> {
        launch
            .and_then(|ordinal| self.launch_admitted[ordinal].get(name))
            .map(Vec::as_slice)
            .or_else(|| self.admitted.get(name).map(Vec::as_slice))
    }

    /// Whether `condition` has a conjunct mentioning `param` that is not
    /// already decided at `row` rows by `statics` and singleton entry
    /// parameters.
    fn condition_depends_on_param(
        &self,
        condition: &NativeCondition,
        row: u64,
        param: &str,
    ) -> bool {
        let mut conjuncts = Vec::new();
        condition.conjuncts(&mut conjuncts);
        conjuncts.into_iter().any(|conjunct| {
            let mut names = Vec::new();
            conjunct.parameters(&mut names);
            if !names.iter().any(|name| name == param) {
                return false;
            }
            conjunct
                .decided(
                    &|dimension: &str| {
                        if dimension == self.row_dim {
                            Some(row)
                        } else {
                            self.statics.static_value(dimension)
                        }
                    },
                    &|name: &str| {
                        self.admitted
                            .get(name)
                            .and_then(|values| (values.len() == 1).then_some(values[0]))
                    },
                )
                .is_none()
        })
    }

    /// Whether `row` rows have more than one reachable configuration: at
    /// least one launch-scoped parameter of an active launch, or one entry
    /// parameter that an active launch or scratch buffer depends on (or an
    /// ownerless entry parameter), has more than one admitted value.
    fn has_tunable_choice(&self, row: u64) -> bool {
        let active_launches: Vec<usize> = self
            .implementation
            .launches
            .iter()
            .enumerate()
            .filter_map(|(ordinal, launch)| {
                self.can_hold(launch.when.as_ref(), Some(ordinal), row)
                    .then_some(ordinal)
            })
            .collect();
        if active_launches.iter().any(|&ordinal| {
            self.launch_admitted[ordinal]
                .values()
                .any(|values| values.len() > 1)
        }) {
            return true;
        }
        let active_scratch: Vec<usize> = self
            .implementation
            .scratch
            .iter()
            .enumerate()
            .filter_map(|(ordinal, scratch)| {
                self.can_hold(scratch.when.as_ref(), None, row)
                    .then_some(ordinal)
            })
            .collect();
        for (&name, values) in &self.admitted {
            if values.len() <= 1 {
                continue;
            }
            if self.ownerless_entry_params.contains(&name) {
                return true;
            }
            let affects_launch = active_launches.iter().any(|&ordinal| {
                let launch = &self.implementation.launches[ordinal];
                launch.dispatch_parameters().iter().any(|p| p == name)
                    || launch.when.as_ref().is_some_and(|when| {
                        self.condition_depends_on_param(when, row, name)
                    })
            });
            if affects_launch {
                return true;
            }
            let affects_scratch = active_scratch.iter().any(|&ordinal| {
                let scratch = &self.implementation.scratch[ordinal];
                let mut bytes_params = Vec::new();
                scratch.bytes.parameters(&mut bytes_params);
                bytes_params.iter().any(|p| p == name)
                    || scratch.when.as_ref().is_some_and(|when| {
                        self.condition_depends_on_param(when, row, name)
                    })
            });
            if affects_scratch {
                return true;
            }
        }
        false
    }

    /// Whether the set of legal configurations can differ between `left_rows`
    /// and `right_rows`: true when any launch whose `shared_bytes` or
    /// `group_extent` reads `self.row_dim` changes activity across the
    /// boundary, varies in evaluated resource demand, or also depends on a
    /// non-singleton parameter (so different row counts can admit different
    /// subsets of configurations).
    fn legal_configs_differ(&self, left_rows: &[u64], right_rows: &[u64]) -> bool {
        let reads_row = |expr: &NativeNatExpr| -> bool {
            let mut dims = Vec::new();
            expr.dimensions(&mut dims);
            dims.iter().any(|dim| dim == self.row_dim)
        };
        let eval_row_expr = |expr: &NativeNatExpr, ordinal: usize, row: u64| -> Option<u64> {
            expr.evaluate(
                &|dim: &str| {
                    if dim == self.row_dim {
                        Some(row)
                    } else {
                        self.statics.static_value(dim)
                    }
                },
                &|name: &str| {
                    self.values(Some(ordinal), name)
                        .and_then(|values| (values.len() == 1).then_some(values[0]))
                },
            )
            .ok()
        };
        for (ordinal, launch) in self.implementation.launches.iter().enumerate() {
            let row_exprs: Vec<&NativeNatExpr> = std::iter::once(&launch.shared_bytes)
                .chain(launch.group_extent.iter())
                .filter(|expr| reads_row(expr))
                .collect();
            if row_exprs.is_empty() {
                continue;
            }
            let left_active = left_rows
                .iter()
                .any(|&row| self.can_hold(launch.when.as_ref(), Some(ordinal), row));
            let right_active = right_rows
                .iter()
                .any(|&row| self.can_hold(launch.when.as_ref(), Some(ordinal), row));
            if left_active != right_active {
                return true;
            }
            if !left_active {
                continue;
            }
            for expr in row_exprs {
                let mut left_vals: Vec<Option<u64>> = left_rows
                    .iter()
                    .filter(|&&row| self.can_hold(launch.when.as_ref(), Some(ordinal), row))
                    .map(|&row| eval_row_expr(expr, ordinal, row))
                    .collect();
                let mut right_vals: Vec<Option<u64>> = right_rows
                    .iter()
                    .filter(|&&row| self.can_hold(launch.when.as_ref(), Some(ordinal), row))
                    .map(|&row| eval_row_expr(expr, ordinal, row))
                    .collect();
                // If any evaluation depends on a non-singleton parameter, the
                // legal subset can differ between different row counts.
                if left_vals.iter().any(Option::is_none) || right_vals.iter().any(Option::is_none) {
                    return true;
                }
                left_vals.sort_unstable();
                left_vals.dedup();
                right_vals.sort_unstable();
                right_vals.dedup();
                if left_vals != right_vals {
                    return true;
                }
            }
        }
        false
    }

    /// Whether `condition`, of launch `launch` or of a scratch buffer, can
    /// hold at `row` rows ([`can_hold`] over [`Self::values`]).
    fn can_hold(&self, condition: Option<&NativeCondition>, launch: Option<usize>, row: u64) -> bool {
        condition.is_none_or(|condition| {
            can_hold(condition, self.row_dim, row, self.statics, &|name: &str| {
                let values = self.values(launch, name)?;
                values.iter().copied().min().zip(values.iter().copied().max())
            })
        })
    }

    /// Canonical launch ordinal for `ordinal`: when `launch` is `alike(target)`
    /// and both launches declare identical parameter sets (same names and value
    /// domains, independent of order), collapse to `target` so `alike`
    /// row-bound variants (such as Vulkan `gemv1..8` / `choice..8` and Metal
    /// `gemv_pair` / `gemv_rows`) share one tuning unit rather than splitting
    /// per row count.
    fn canonical_launch(&self, ordinal: usize) -> usize {
        let launch = &self.implementation.launches[ordinal];
        let Some(target) = launch.alike else {
            return ordinal;
        };
        let other = &self.implementation.launches[target];
        let same_params = launch.params.len() == other.params.len()
            && launch.params.iter().zip(&other.params).all(|(a, b)| {
                if a.name != b.name || a.values.len() != b.values.len() {
                    return false;
                }
                let mut av = a.values.clone();
                let mut bv = b.values.clone();
                av.sort_unstable();
                bv.sort_unstable();
                av == bv
            });
        if same_params { target } else { ordinal }
    }

    /// What `row` rows can run: each canonical launch, then each scratch
    /// buffer, by whether its condition can hold there. The parameters a
    /// range's search has to choose follow from it: those its launches read.
    fn reach(&self, row: u64) -> Vec<bool> {
        let mut launches = vec![false; self.implementation.launches.len()];
        for (ordinal, launch) in self.implementation.launches.iter().enumerate() {
            if self.can_hold(launch.when.as_ref(), Some(ordinal), row) {
                launches[self.canonical_launch(ordinal)] = true;
            }
        }
        let scratch = self
            .implementation
            .scratch
            .iter()
            .map(|scratch| self.can_hold(scratch.when.as_ref(), None, row));
        launches.into_iter().chain(scratch).collect()
    }

    /// The tuning parameters launch `launch`'s grid axis `axis` reads, with
    /// every assignment of the values they can take ([`Self::values`]),
    /// where the axis reads the rows too: what [`tiling`] groups. None for
    /// any other axis, which no parameter tiles the rows of.
    ///
    /// # Panics
    ///
    /// Where the axis reads an undeclared parameter: the checker admits
    /// none such.
    fn tiled(&self, launch: usize, axis: &NativeNatExpr) -> Option<(Vec<String>, Vec<Vec<u64>>)> {
        let (mut dimensions, mut names) = (Vec::new(), Vec::new());
        axis.dimensions(&mut dimensions);
        axis.parameters(&mut names);
        if names.is_empty() || !dimensions.iter().any(|name| name == self.row_dim) {
            return None;
        }
        let domains = names
            .iter()
            .map(|name| {
                self.values(Some(launch), name)
                    .unwrap_or_else(|| panic!("grid parameter `{name}` is declared"))
            })
            .collect::<Vec<_>>();
        let assignments = assignments(&domains);
        Some((names, assignments))
    }
}

/// The values of entry parameter `name`, declared with `values`, that
/// `statics` admit: the value they fix it at
/// (`NativeSpecialization::param`), else each declared value that no
/// conjunct of the declaration's `where` (`conjuncts`) rules out by the
/// statics and that value alone. A launch only an unadmitted value selects
/// cannot run.
///
/// # Panics
///
/// Where they admit none: such statics lie outside the declaration's
/// domain, which a unit's never do.
fn admitted(name: &str, values: &[u64], conjuncts: &[&NativeCondition], statics: &NativeSpecialization) -> Vec<u64> {
    admitted_with_known(name, values, conjuncts, statics, &BTreeMap::new())
}

fn admitted_with_known(
    name: &str,
    values: &[u64],
    conjuncts: &[&NativeCondition],
    statics: &NativeSpecialization,
    known: &BTreeMap<&str, u64>,
) -> Vec<u64> {
    let admitted = match statics.param(name) {
        Some(value) => vec![value],
        None => values
            .iter()
            .copied()
            .filter(|&value| {
                conjuncts.iter().all(|conjunct| {
                    conjunct.decided(
                        &|dimension: &str| statics.static_value(dimension),
                        &|parameter: &str| {
                            if parameter == name {
                                Some(value)
                            } else {
                                known.get(parameter).copied()
                            }
                        },
                    ) != Some(false)
                })
            })
            .collect(),
    };
    assert!(!admitted.is_empty(), "the statics admit a value of `{name}`");
    admitted
}

/// Whether `condition` can hold at `row` rows: unless it is false at every
/// value of the parameters it reads within `bounds` (the least and the
/// greatest each can take), at the rows and `statics`. A condition that
/// reads another dimension of the call is not decided by the rows, and can
/// hold at every row count.
fn can_hold(
    condition: &NativeCondition,
    row_dim: &str,
    row: u64,
    statics: &NativeSpecialization,
    bounds: &impl Fn(&str) -> Option<(u64, u64)>,
) -> bool {
    condition.may_hold(
        &|name: &str| {
            if name == row_dim {
                Some((row, row))
            } else {
                statics.static_value(name).map(|value| (value, value))
            }
        },
        bounds,
    )
}

/// Every assignment of one value from each of `domains`, in their order.
fn assignments(domains: &[&[u64]]) -> Vec<Vec<u64>> {
    domains.iter().fold(vec![Vec::new()], |partial, values| {
        partial
            .iter()
            .flat_map(|prefix| {
                values.iter().map(move |value| {
                    let mut assignment = prefix.clone();
                    assignment.push(*value);
                    assignment
                })
            })
            .collect()
    })
}

/// How the grid axis `axis` groups `assignments` of the parameters `names`
/// at `row` rows and `statics`: for each assignment, the first that
/// dispatches as many groups along the axis as it does. An axis that does
/// not evaluate (it reads another dimension of the call) groups them all
/// as one, at every row count.
fn tiling(
    axis: &NativeNatExpr,
    names: &[String],
    assignments: &[Vec<u64>],
    row_dim: &str,
    row: u64,
    statics: &NativeSpecialization,
) -> Vec<usize> {
    let groups = assignments
        .iter()
        .map(|assignment| {
            axis.evaluate(
                &|name: &str| {
                    if name == row_dim {
                        Some(row)
                    } else {
                        statics.static_value(name)
                    }
                },
                &|name: &str| {
                    names
                        .iter()
                        .position(|candidate| candidate == name)
                        .map(|position| assignment[position])
                },
            )
            .ok()
        })
        .collect::<Vec<_>>();
    groups
        .iter()
        .map(|count| {
            groups
                .iter()
                .position(|other| other == count)
                .expect("an assignment groups with itself")
        })
        .collect()
}

/// The ranges of `served`, the rows an entry takes, that it is tuned and
/// dispatched by: `served` cut at each of `cuts` ([`row_cuts`]) inside it,
/// where the case's points (`points`, the rows it is measured at) lie on
/// both sides. A range that would hold none of them joins the range below
/// it, or the first joins the one above: every range holds a point of its
/// own, and every served row a range.
///
/// # Panics
///
/// Where no point lies in `served`: such a case serves nothing it is
/// measured at.
pub(crate) fn row_ranges(served: Range<u64>, cuts: &[u64], points: &[u64]) -> Vec<Range<u64>> {
    let held = |rows: Range<u64>| points.iter().any(|point| rows.contains(point));
    assert!(held(served.clone()), "a case is measured at rows it serves");
    let mut cuts = cuts
        .iter()
        .copied()
        .filter(|cut| served.start < *cut && *cut < served.end)
        .collect::<Vec<_>>();
    cuts.sort_unstable();
    cuts.dedup();
    let mut starts = vec![served.start];
    for cut in cuts {
        let open = *starts.last().expect("a partition starts at the served rows' start");
        if held(open..cut) && held(cut..served.end) {
            starts.push(cut);
        }
    }
    let ends = starts.iter().skip(1).copied().chain([served.end]);
    starts.iter().zip(ends).map(|(&start, end)| start..end).collect()
}

/// A tuning case restricted to a range of the rows it serves. Everything
/// but identity, points and ownership of launches is the case's own.
#[derive(Clone)]
pub(crate) struct Ranged<T> {
    case: T,
    rows: Range<u64>,
}

impl<T> Ranged<T> {
    pub(crate) fn new(case: T, rows: Range<u64>) -> Self {
        Self { case, rows }
    }

    /// The rows the unit serves.
    pub(crate) fn rows(&self) -> &Range<u64> {
        &self.rows
    }
}

/// `bindings` with the range that identifies its unit; an unbounded range
/// is written open (`M=9..`).
fn identify(bindings: String, rows: &Range<u64>) -> String {
    if rows.end == u64::MAX {
        format!("{bindings},M={}..", rows.start)
    } else {
        format!("{bindings},M={}..{}", rows.start, rows.end)
    }
}

impl<T: EntryTuning> EntryTuning for Ranged<T> {
    type Entry = T::Entry;
    type Case = T::Case;

    fn bindings(&self) -> String {
        identify(self.case.bindings(), &self.rows)
    }
    fn launches(&self) -> usize {
        self.case.launches()
    }
    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        self.case.statics(inputs)
    }
    fn routed_work(&self) -> Option<super::RoutedWork> {
        self.case.routed_work()
    }
    fn unit_work(&self, statics: &BTreeMap<String, u64>) -> super::UnitWork {
        self.case.unit_work(statics)
    }
    /// The case's points at the range's rows, weighed among themselves.
    ///
    /// # Panics
    ///
    /// Where the range holds none: [`row_ranges`] forms none such.
    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        let held = self
            .case
            .points(limits)
            .into_iter()
            .filter(|point| self.rows.contains(&point.rows))
            .collect::<Vec<_>>();
        assert!(!held.is_empty(), "row range {:?} holds none of its case's points", self.rows);
        normalized(held)
    }
    fn launch_rows(&self, launch: &Launch) -> u64 {
        self.case.launch_rows(launch)
    }
    fn row_dimension(&self) -> &'static str {
        self.case.row_dimension()
    }
    fn row_regime_cuts(&self) -> &'static [u64] {
        self.case.row_regime_cuts()
    }
    fn invocation_rows(&self, launch: &Launch, representatives: &[u64]) -> Option<u64> {
        if !self.rows.contains(&self.case.launch_rows(launch)) {
            return None;
        }
        self.case.invocation_rows(launch, representatives)
    }
    fn served_dimensions(&self, shapes: &[PointShape]) -> Vec<BTreeMap<String, u64>> {
        self.case.served_dimensions(shapes)
    }
    fn search_starts(
        &self,
        _rows: &Range<u64>,
        device: &Device,
        implementation: &seismic::OnDevice,
        statics: &NativeSpecialization,
        limits: TuningLimits,
    ) -> Vec<ParameterValues> {
        self.case.search_starts(&self.rows, device, implementation, statics, limits)
    }
    fn workload(&self, cases: usize) -> seismic::WorkloadRotation {
        self.case.workload(cases)
    }
    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, BuildError> {
        self.case.rotation(inputs, point)
    }
    fn args<'a>(case: &'a mut Self::Case) -> <Self::Entry as seismic::Entry>::Args<'a> {
        T::args(case)
    }
    fn state(case: &Self::Case) -> Vec<(&'static str, &CaseState)> {
        T::state(case)
    }
    #[cfg(feature = "tuning-survey")]
    fn tune(
        &self,
        charges: &seismic::Charges,
        statics: &NativeSpecialization,
        points: &mut dyn seismic::PointSource<'_, Self::Entry>,
        validation: seismic::NumericalRequirement,
        strategy: Strategy,
    ) -> Result<TuningResult, TuneError> {
        self.case.tune(charges, statics, points, validation, strategy)
    }
    fn open(
        &self,
        charges: &seismic::Charges,
        statics: &NativeSpecialization,
        validation: seismic::NumericalRequirement,
    ) -> Result<Box<dyn EntrySearch<Self::Entry>>, TuneError> {
        self.case.open(charges, statics, validation)
    }
    fn digest(&self, device: &Device, statics: &NativeSpecialization) -> Result<String, TuneError> {
        self.case.digest(device, statics)
    }
    fn stored_valid(&self, device: &Device, specialization: &NativeSpecialization) -> bool {
        self.case.stored_valid(device, specialization)
    }
    fn entry(&self) -> seismic::BoundEntry<Self::Entry> {
        self.case.entry()
    }
}
