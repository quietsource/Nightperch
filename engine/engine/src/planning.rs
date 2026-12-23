//! The one derivation of a model's execution plan draft from a resolved
//! execution manifest and a selected device. The production load and
//! metadata-only assessment both plan through here, so assessment sees
//! exactly the components, method, codec and resource limits a load uses.
//!
//! Only the manifest's device-free facts are read: the package manifest's
//! tensor directory (a header-only open is sufficient), the model
//! definition, the resolved model policy and the service limits.

use crate::assessment::Measurements;
use crate::options::{DraftPolicy, ExecutionManifest, ResolvedMethod, ResolvedModelPolicy};
use perchcore_batching::MAX_CLASS_ROWS;
use perchcore_executor::{
    image_cell_limit, max_image_cells,
    platform::{self, PlatformError, SelectedDevice},
    BackendPlan, ComponentSelection,
    DraftWidths,
    ChargedDraft, ExecutionPlanDraft, ExecutionPlanner, HeldCharge, MemoryBudget, PlanError, PlanForm, PlanPrices, Placed, PlannedMethod, PrefillAllowance, ResourceLimits,
    assessment::{launch_prices, ExecutorCosts, Priced},
};
use perchcore_scheduler::ServiceLimits;
use seismic::Devices;
use std::fmt;

pub use perchcore_executor::mesh::{
    sharded_mesh_unsupported_feature, sharded_mesh_unsupported_output_form,
};
pub use perchcore_executor::platform::same_device_model;

#[derive(Clone, Debug, PartialEq)]
pub enum ExecutionPlanningError {
    /// The service's token allowance needs more rows than one launch class admits.
    LaunchRows { required: usize, admitted: usize },
    /// The policy exports logits for more rows than one launch carries.
    LogitsRows { required: usize, admitted: usize },
    /// The execution planner rejected the model on this device.
    Plan(PlanError),
}

impl fmt::Display for ExecutionPlanningError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LaunchRows { required, admitted } => write!(
                formatter,
                "service policy requires {required} rows but the execution contract admits at most {admitted}"
            ),
            Self::LogitsRows { required, admitted } => write!(
                formatter,
                "model policy exports logits for {required} rows but a launch carries at most {admitted}"
            ),
            Self::Plan(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for ExecutionPlanningError {}

/// Select the manifest's device as a load and its preview do, measuring
/// nothing: what its graphs hold is the measurement job's point, read from
/// its kernel cache's records, its backend's bound until stored there
/// (`platform::select_recorded`).
pub(crate) fn select_load_device(
    catalog: &Devices,
    manifest: &ExecutionManifest,
) -> Result<SelectedDevice, PlatformError> {
    platform::select_recorded(
        catalog,
        manifest.path,
        manifest.primary_device_request(),
        &manifest.release,
        manifest.kernel_cache.as_deref(),
    )
}

/// Plan the manifest's model on the selected device using the static stable
/// capacity budget ([`MemoryBudget::of_selected_stable`]).
pub fn plan_execution<C: HeldCharge>(
    manifest: &ExecutionManifest,
    selected: &SelectedDevice,
) -> Result<ChargedDraft<C>, ExecutionPlanningError> {
    let budget = MemoryBudget::of_selected_stable(selected).map_err(ExecutionPlanningError::Plan)?;
    plan_resident(manifest, selected).and_then(|resident| {
        plan_banked(manifest, selected, resident, manifest.plan_form, &budget)
            .map(|(draft, _)| draft)
    })
}

/// [`plan_execution`]'s plan before its expert bank: every expert resident.
pub fn plan_resident(
    manifest: &ExecutionManifest,
    selected: &SelectedDevice,
) -> Result<ExecutionPlanDraft, ExecutionPlanningError> {
    let (selection, method, limits) = planner_inputs(manifest, selected.info.backend())?;
    // Extending a separate draft past its native block (`extended_max_proposals`)
    // to fill the next verify row class (`row_class = 8`) is free on unified
    // memory (`HostTier::Unified`), where `shared_decode_stage` is zero bytes.
    // On discrete tiered GPUs (`HostTier::Linked`), widening `decode_rows`
    // expands `shared_decode_stage` (stealing resident VRAM slots) and exposes
    // NVMe traffic on rejected lookahead tail positions, so keep the draft's
    // native block width.
    let is_linked = matches!(
        platform::host_tier(&selected.reading.topology, &selected.info),
        Some(perchcore_executor::HostTier::Linked)
    );
    let method = match method {
        PlannedMethod::DFlash { proposals, widths } if is_linked => {
            let native = manifest.definition.draft.as_ref().map_or(proposals, |draft| {
                draft
                    .max_proposals()
                    .min(u64::from(perchcore_executor::MAX_DRAFT_PROPOSALS)) as u8
            });
            let capped = proposals.min(native);
            let widths = match widths {
                DraftWidths::Adaptive | DraftWidths::AdaptiveWidened { .. } => {
                    DraftWidths::Adaptive
                }
                DraftWidths::Fixed(w) => DraftWidths::Fixed(w.min(capped)),
            };
            PlannedMethod::DFlash {
                proposals: capped,
                widths,
            }
        }
        // On unified memory (`HostTier::Unified`) or fully-resident loads,
        // widen linear target verify capacity up to `MAX_DRAFT_PROPOSALS` (15,
        // `M = 16`) for zero-cost PLD leaf-grafting onto DSpark's `G = 5..7`
        // neural spine without widening DSpark's neural block passes. Tight
        // memory budgets automatically step down via `with_decode_rows_cap(8)`.
        PlannedMethod::DFlash {
            proposals,
            widths: DraftWidths::Adaptive,
        } if proposals < perchcore_executor::MAX_DRAFT_PROPOSALS => PlannedMethod::DFlash {
            proposals,
            widths: DraftWidths::AdaptiveWidened {
                max_verify: perchcore_executor::MAX_DRAFT_PROPOSALS,
            },
        },
        other => other,
    };
    let resident = ExecutionPlanner::prepare(
        selected,
        &manifest.package,
        &manifest.definition,
        selection,
        manifest.path,
        method,
        manifest.model.kv_codec,
        limits,
    )
    .map_err(ExecutionPlanningError::Plan)?;
    Ok(match manifest.model.record_routes {
        true => resident.recording_routes(),
        false => resident,
    })
}

/// Extra device memory headroom above a whole-resident 512-row plan required
/// to promote prefill launches to 2048 rows (+~570 MiB workspace).
pub const PREFILL_2048_HEADROOM_BYTES: u64 = 2 << 30;
/// Extra device memory headroom above a whole-resident 512-row plan required
/// to promote prefill launches to 4096 rows (+~1.33 GiB workspace).
pub const PREFILL_4096_HEADROOM_BYTES: u64 = 4 << 30;

/// The VRAM-gated prefill launch row count for a whole-resident load on
/// `backend` with `headroom_bytes` spare device memory beyond the 512-row
/// whole-resident plan (weights, KV state, and 512-row scratch).
///
/// Only [`PrefillAllowance::Auto`] on CUDA and Metal promotes; tight budgets,
/// streamed loads, explicit prefill budgets (including explicit 512), and
/// other backends preserve the requested token allowance verbatim.
pub const fn vram_gated_prefill_rows(
    backend: seismic::BackendName,
    prefill: PrefillAllowance,
    headroom_bytes: u64,
) -> usize {
    let PrefillAllowance::Auto = prefill else {
        return prefill.tokens();
    };
    let current_rows = prefill.tokens();
    if !matches!(backend, seismic::BackendName::Cuda | seismic::BackendName::Metal) {
        return current_rows;
    }
    if headroom_bytes >= PREFILL_4096_HEADROOM_BYTES {
        4096
    } else if headroom_bytes >= PREFILL_2048_HEADROOM_BYTES {
        2048
    } else {
        current_rows
    }
}

/// When a whole-resident load on CUDA or Metal has ample VRAM headroom beyond
/// its auto 512-row plan, promote `max_launch_rows` and `max_prefill_rows`
/// to `4096` (or `2048`), keeping the original 512-row whole plan if a larger
/// launch class would not fit whole.
fn promote_whole_prefill<C: HeldCharge>(
    manifest: &ExecutionManifest,
    selected: &SelectedDevice,
    measurements: &Measurements,
    whole: ChargedDraft<C>,
    budget: &MemoryBudget,
    check_recording: &impl Fn(&ChargedDraft<C>) -> Result<(), ExecutionPlanningError>,
) -> Result<ChargedDraft<C>, ExecutionPlanningError> {
    check_recording(&whole)?;
    let current_rows = whole.draft().policy().limits().max_prefill_rows;
    let headroom = budget
        .room(whole.draft(), whole.charge())
        .map_err(ExecutionPlanningError::Plan)?;
    let target_rows =
        vram_gated_prefill_rows(selected.info.backend(), manifest.service.prefill, headroom);
    if target_rows <= current_rows {
        return Ok(whole);
    }
    let candidates: &[usize] = if target_rows >= 4096 {
        &[4096, 2048]
    } else {
        &[2048]
    };
    for &rows in candidates {
        let mut promoted_manifest = manifest.clone();
        promoted_manifest.service.prefill = PrefillAllowance::Explicit(rows);
        let Ok(promoted_resident) = plan_resident(&promoted_manifest, selected) else {
            continue;
        };
        let promoted_prices = plan_prices(measurements, &promoted_resident);
        if let Ok(Placed::Whole(promoted_whole)) = promoted_resident.placed(
            &promoted_manifest.definition,
            promoted_manifest.model.weight_bound,
            &promoted_prices,
            budget,
        ) {
            if check_recording(&promoted_whole).is_ok() {
                return Ok(promoted_whole);
            }
        }
    }
    Ok(whole)
}

/// Minimum committed resident expert slots a 512-row streamed bank must hold
/// before auto prefill promotion considers larger chunk sizes (`4096`/`2048`/`1024`),
/// ensuring tight-VRAM streamed caps never trade away a small expert bank.
pub const STREAMED_PREFILL_MIN_BASE_SLOTS: u64 = 64;

/// Minimum number of prompt chunks (`ExpertBankPlan::places`) a streamed load
/// keeps across its context window so the expert-streaming conveyor overlaps
/// PCIe transfers with GPU compute instead of collapsing to a serialized chunk.
pub const STREAMED_PREFILL_MIN_PLACES: u64 = 4;

/// Whether a 512-row streamed bank on `backend` with `base_slots` resident
/// slots out of `ceiling` is eligible for auto prefill chunk promotion.
pub const fn streamed_prefill_eligible(
    backend: seismic::BackendName,
    prefill: PrefillAllowance,
    base_slots: u64,
    ceiling: u64,
) -> bool {
    matches!(prefill, PrefillAllowance::Auto)
        && matches!(
            backend,
            seismic::BackendName::Cuda | seismic::BackendName::Metal | seismic::BackendName::Cpu
        )
        && base_slots >= STREAMED_PREFILL_MIN_BASE_SLOTS
        && base_slots * 2 >= ceiling
}

/// Largest candidate prefill chunk (`2048` or `1024`) given the 512-row bank's
/// `base_places` that still leaves at least [`STREAMED_PREFILL_MIN_PLACES`]
/// pipeline places.
pub const fn streamed_prefill_max_rows(current_rows: usize, base_places: u64) -> usize {
    let scale = (base_places / STREAMED_PREFILL_MIN_PLACES) as usize;
    let cap = current_rows.saturating_mul(scale);
    if cap >= 2048 {
        2048
    } else if cap >= 1024 {
        1024
    } else {
        current_rows
    }
}

/// Whether a promoted streamed bank retains at least 90% of the 512-row plan's
/// resident VRAM slots, preserves full host-tier slot coverage (never dropping
/// any host-tier slots and risking new file misses), keeps at least
/// [`STREAMED_PREFILL_MIN_PLACES`] pipeline places, and stays at or above the
/// bank's minimum progress floor (`ExpertBankPlan::floor`).
pub const fn streamed_prefill_retains_bank(
    base_slots: u64,
    base_host_slots: u64,
    promoted_slots: u64,
    promoted_host_slots: u64,
    promoted_floor: u64,
    promoted_places: u64,
) -> bool {
    promoted_places >= STREAMED_PREFILL_MIN_PLACES
        && promoted_slots >= promoted_floor
        && promoted_slots * 10 >= base_slots * 9
        && promoted_host_slots >= base_host_slots
}

/// Whether `promoted` is a strict upgrade over `base` under measured bank and
/// compute prices: prefill must strictly improve and decode step cost (which
/// prices device hits, host-link transfers, and file-tier misses) must not
/// regress (`promoted.decode_step_s <= base.decode_step_s`). Returns `false`
/// on any non-finite or non-positive figure so unknown tradeoffs always retain
/// the baseline.
pub fn streamed_prefill_cost_improves(
    base: perchcore_executor::StreamedPrefillCosts,
    promoted: perchcore_executor::StreamedPrefillCosts,
) -> bool {
    let valid = |v: f64| v.is_finite() && v > 0.0;
    valid(base.decode_step_s)
        && valid(base.prefill_prompt_s)
        && valid(promoted.decode_step_s)
        && valid(promoted.prefill_prompt_s)
        && promoted.prefill_prompt_s < base.prefill_prompt_s
        && promoted.decode_step_s <= base.decode_step_s
}

/// When a streamed load on CUDA, Metal, or CPU holds an ample resident expert
/// bank under `PrefillAllowance::Auto`, promote `max_launch_rows` and
/// `max_prefill_rows` to the largest of `2048`, `1024` that keeps at least
/// [`STREAMED_PREFILL_MIN_PLACES`] pipeline places across context, fits
/// `budget` while retaining >= 90% of VRAM expert slots and 100% of host-tier
/// slots, stays at or above the bank's minimum progress floor, AND strictly
/// improves measured prefill cost without regressing measured decode cost
/// under [`PlanPrices::streamed_prefill_costs`]. Any adverse or unmeasured
/// tradeoff retains the baseline.
fn promote_streamed_prefill<C: HeldCharge>(
    manifest: &ExecutionManifest,
    selected: &SelectedDevice,
    measurements: &Measurements,
    base_prices: &Priced<PlanPrices>,
    form: Option<PlanForm>,
    streamed: ChargedDraft<C>,
    budget: &MemoryBudget,
    check_recording: &impl Fn(&ChargedDraft<C>) -> Result<(), ExecutionPlanningError>,
) -> ChargedDraft<C> {
    let current_rows = streamed.draft().policy().limits().max_prefill_rows;
    let Some(base_bank) = streamed.draft().load().expert_bank() else {
        return streamed;
    };
    let (base_slots, base_host_slots, base_ceiling, base_places) = (
        base_bank.slots,
        base_bank.host_slots,
        base_bank.ceiling,
        base_bank.places,
    );
    if !streamed_prefill_eligible(
        selected.info.backend(),
        manifest.service.prefill,
        base_slots,
        base_ceiling,
    ) {
        return streamed;
    }
    let base_elastic_home = !base_bank.whole() && base_bank.may_hold_homes();
    let max_rows = if base_elastic_home {
        // An elastic bank whose ceiling reaches `max_slots` runs short contexts
        // at full `RunStage::Resident` speed (zero streaming misses to amortize).
        // Gate prefill row promotion with the exact same single-owner headroom
        // ladder (`vram_gated_prefill_rows`) used by `promote_whole_prefill` so
        // tight discrete GPUs never double `GroupBuffers` + `prefill_arena` and
        // crowd out `bank_free()`.
        let short_headroom = streamed
            .draft()
            .short_context_whole_headroom_bytes(streamed.charge(), budget)
            .unwrap_or(0);
        let gated = vram_gated_prefill_rows(
            selected.info.backend(),
            manifest.service.prefill,
            short_headroom,
        );
        let streamed_cap = if base_places >= 8 * STREAMED_PREFILL_MIN_PLACES {
            streamed_prefill_max_rows(current_rows, base_places).max(4096)
        } else {
            streamed_prefill_max_rows(current_rows, base_places)
        };
        streamed_cap.min(gated)
    } else {
        streamed_prefill_max_rows(current_rows, base_places)
    };
    if max_rows <= current_rows {
        return streamed;
    }
    let Priced::Measured(base_plan_prices) = base_prices else {
        return streamed;
    };
    let base_held_pass = streamed.charge().held_pass.get() as u64;
    let Ok(Priced::Measured(base_costs)) = base_plan_prices.streamed_prefill_costs(
        streamed.draft(),
        &manifest.definition,
        base_held_pass,
    ) else {
        return streamed;
    };
    let candidates: &[usize] = if max_rows >= 4096 {
        &[4096, 2048, 1024]
    } else {
        &[2048, 1024]
    };
    for &rows in candidates {
        if rows > max_rows || rows <= current_rows {
            continue;
        }
        let mut promoted_manifest = manifest.clone();
        promoted_manifest.service.prefill = PrefillAllowance::Explicit(rows);
        let Ok(promoted_resident) = plan_resident(&promoted_manifest, selected) else {
            continue;
        };
        let promoted_prices = plan_prices(measurements, &promoted_resident);
        let Priced::Measured(promoted_plan_prices) = &promoted_prices else {
            continue;
        };
        let promoted_short = match form {
            Some(PlanForm::Streamed) => promoted_resident
                .streaming(&promoted_manifest.definition, promoted_manifest.model.weight_bound, budget)
                .ok(),
            _ => match promoted_resident.placed(
                &promoted_manifest.definition,
                promoted_manifest.model.weight_bound,
                &promoted_prices,
                budget,
            ) {
                Ok(Placed::Short(short)) => Some(short),
                _ => None,
            },
        };
        let Some(promoted_short) = promoted_short else {
            continue;
        };
        let Ok(promoted_streamed) =
            promoted_short.streamed(&promoted_manifest.definition, &promoted_prices, budget)
        else {
            continue;
        };
        let Some(promoted_bank) = promoted_streamed.draft().load().expert_bank() else {
            continue;
        };
        if base_bank.whole() && !promoted_bank.whole() {
            continue;
        }
        if !streamed_prefill_retains_bank(
            base_slots,
            base_host_slots,
            promoted_bank.slots,
            promoted_bank.host_slots,
            promoted_bank.floor(),
            promoted_bank.places,
        ) || check_recording(&promoted_streamed).is_err()
        {
            continue;
        }
        let promoted_held_pass = promoted_streamed.charge().held_pass.get() as u64;
        let Ok(Priced::Measured(promoted_costs)) = promoted_plan_prices.streamed_prefill_costs(
            promoted_streamed.draft(),
            &promoted_manifest.definition,
            promoted_held_pass,
        ) else {
            continue;
        };
        // An elastic bank whose ceiling holds every expert (`may_hold_homes`)
        // settles to `RunStage::Resident` at short contexts (zero short-context
        // decode delta between `base` and `promoted`); allow prefill promotion
        // when both plans retain `may_hold_homes()` and full-context worst-case
        // streamed decode cost stays within 5%.
        let valid = |v: f64| v.is_finite() && v > 0.0;
        let elastic_home_upgrade = base_elastic_home
            && promoted_bank.may_hold_homes()
            && valid(base_costs.decode_step_s)
            && valid(base_costs.prefill_prompt_s)
            && valid(promoted_costs.decode_step_s)
            && valid(promoted_costs.prefill_prompt_s)
            && promoted_costs.prefill_prompt_s < base_costs.prefill_prompt_s
            && promoted_costs.decode_step_s <= base_costs.decode_step_s * 1.05;
        if streamed_prefill_cost_improves(base_costs, promoted_costs) || elastic_home_upgrade {
            return promoted_streamed;
        }
    }
    streamed
}

/// Plan `resident` against `budget`, honoring `form` when decided:
/// - `None`: decide the form against `budget` (whole if it fits, else streamed)
///   and return `(draft, form)`.
/// - `Some(PlanForm::Whole)`: require a whole plan fitting `budget`; fail
///   immediately with `CapacityError` if not.
/// - `Some(PlanForm::Streamed)`: plan a streamed bank sized to `budget`.
pub fn plan_banked<C: HeldCharge>(
    manifest: &ExecutionManifest,
    selected: &SelectedDevice,
    resident: ExecutionPlanDraft,
    form: Option<PlanForm>,
    budget: &MemoryBudget,
) -> Result<(ChargedDraft<C>, PlanForm), ExecutionPlanningError> {
    let measurements = match manifest.kernel_cache.as_deref() {
        None => Measurements::Unavailable {
            reason: "the load keeps no kernel cache, which holds the machine's figures".into(),
        },
        Some(kernels) => crate::assessment::stored_measurements(
            &selected.reading.topology,
            &selected.info,
            kernels,
            manifest.store(),
        ),
    };
    if let Measurements::Pending(pending) = measurements {
        return Err(ExecutionPlanningError::Plan(PlanError::Pending(pending)));
    }
    plan_banked_with_measurements(manifest, selected, resident, form, budget, &measurements)
}

fn plan_banked_with_measurements<C: HeldCharge>(
    manifest: &ExecutionManifest,
    selected: &SelectedDevice,
    resident: ExecutionPlanDraft,
    form: Option<PlanForm>,
    budget: &MemoryBudget,
    measurements: &Measurements,
) -> Result<(ChargedDraft<C>, PlanForm), ExecutionPlanningError> {
    let prices = plan_prices(measurements, &resident);
    let check_recording = |whole: &ChargedDraft<C>| -> Result<(), ExecutionPlanningError> {
        // A recording load reads its routing from its bank's routing
        // records, which a load of no bank keeps none of.
        if manifest.model.record_routes && whole.draft().load().expert_bank().is_none() {
            return Err(ExecutionPlanningError::Plan(PlanError::Topology(
                "a load recording its routes holds its experts in a bank: it reads them from the bank's routing records",
            )));
        }
        Ok(())
    };
    let short = match form {
        None => match resident
            .placed(&manifest.definition, manifest.model.weight_bound, &prices, budget)
            .map_err(ExecutionPlanningError::Plan)?
        {
            Placed::Whole(whole) => {
                let whole = promote_whole_prefill(
                    manifest,
                    selected,
                    measurements,
                    whole,
                    budget,
                    &check_recording,
                )?;
                return Ok((whole, PlanForm::Whole));
            }
            Placed::Short(short) => short,
        },
        Some(PlanForm::Whole) => match resident
            .placed(&manifest.definition, manifest.model.weight_bound, &prices, budget)
            .map_err(ExecutionPlanningError::Plan)?
        {
            Placed::Whole(whole) => {
                let whole = promote_whole_prefill(
                    manifest,
                    selected,
                    measurements,
                    whole,
                    budget,
                    &check_recording,
                )?;
                return Ok((whole, PlanForm::Whole));
            }
            Placed::Short(short) => {
                return Err(ExecutionPlanningError::Plan(short.whole_short_error()));
            }
        },
        Some(PlanForm::Streamed) => resident
            .streaming(&manifest.definition, manifest.model.weight_bound, budget)
            .map_err(ExecutionPlanningError::Plan)?,
    };
    let streamed = short
        .streamed(&manifest.definition, &prices, budget)
        .map_err(ExecutionPlanningError::Plan)?;
    let streamed = promote_streamed_prefill(
        manifest,
        selected,
        measurements,
        &prices,
        form,
        streamed,
        budget,
        &check_recording,
    );
    Ok((streamed, PlanForm::Streamed))
}

/// The prices a plan of `definition` as `plan` (its plan before any bank)
/// settles its held pass on (`PlanPrices`): the executor's costs and the
/// streamed figures `measurements` hold, and its decode on those costs in
/// each form, `plan`'s and the banked plan's streamed form's
/// (`assessment::launch_prices`, `LaunchPrices::launch`). Pending or unavailable as the measurements
/// or their streamed figures are: a plan that holds a bank waits for them.
pub fn plan_prices(measurements: &Measurements, plan: &ExecutionPlanDraft) -> Priced<PlanPrices> {
    match measurements {
        Measurements::Pending(pending) => Priced::Pending(pending.clone()),
        Measurements::Unavailable { reason } => Priced::Unavailable(reason.clone()),
        Measurements::Measured { costs, streamed, .. } => streamed.as_ref().and_then(|figures| {
            let (resident, steps) = (plan.clone(), ExecutorCosts::clone(costs));
            Priced::Measured(PlanPrices::new(
                ExecutorCosts::clone(costs),
                *figures,
                Box::new(move |definition, banked| {
                    let prices = launch_prices(definition, &resident, banked, &steps)?;
                    Ok(Box::new(move |rows, depth| Ok(prices.launch(rows, depth)?)))
                }),
            ))
        }),
    }
}

/// Plan the manifest's model on `backend`, which is all planning reads of a
/// device: the plan a load on any device of that backend executes.
pub fn plan_backend(
    manifest: &ExecutionManifest,
    backend: seismic::BackendName,
) -> Result<BackendPlan, ExecutionPlanningError> {
    let (selection, method, limits) = planner_inputs(manifest, backend)?;
    ExecutionPlanner::backend_plan(
        backend,
        &manifest.package,
        &manifest.definition,
        selection,
        manifest.path,
        method,
        manifest.model.kv_codec,
        limits,
    )
    .map_err(ExecutionPlanningError::Plan)
}

/// The component selection, planned method and resource limits the
/// manifest resolves on `backend`.
fn planner_inputs(
    manifest: &ExecutionManifest,
    backend: seismic::BackendName,
) -> Result<(ComponentSelection, PlannedMethod, ResourceLimits), ExecutionPlanningError> {
    let selection = ComponentSelection {
        head: !matches!(manifest.model.method, ResolvedMethod::Plain),
        vision: manifest.definition.vision.is_some(),
    };
    // A fixed budget drafts its generated width, or a narrower one at a
    // request's end; an adaptive load any width its controller chooses.
    let widths = match manifest.model.draft_policy {
        Some(DraftPolicy::Fixed(budget)) => DraftWidths::Fixed(budget.generated as u8),
        Some(DraftPolicy::Adaptive) | None => DraftWidths::Adaptive,
    };
    let method = match manifest.model.method {
        ResolvedMethod::Plain => PlannedMethod::Plain,
        ResolvedMethod::Mtp {
            greedy_proposals,
            sampled_proposals,
            ..
        } => PlannedMethod::Mtp {
            greedy_proposals,
            sampled_proposals,
            widths,
        },
        ResolvedMethod::DFlash { proposals } => PlannedMethod::DFlash { proposals, widths },
    };
    let image_cells = image_cell_limit(
        &manifest.definition,
        manifest.service.launch_rows(),
        max_image_cells(backend),
    )
    .map_err(ExecutionPlanningError::Plan)?;
    let limits = resource_limits(&manifest.service, &manifest.model, image_cells, backend)?;
    Ok((selection, method, limits))
}

/// The resource limits a load of this manifest plans for, encoding images of
/// at most `image_cells` cells.
fn resource_limits(
    service: &ServiceLimits,
    model: &ResolvedModelPolicy,
    image_cells: usize,
    backend: seismic::BackendName,
) -> Result<ResourceLimits, ExecutionPlanningError> {
    let max_launch_rows = service.launch_rows();
    // Larger prefill classes have a served gain and VRAM headroom gate on
    // CUDA and Metal. Other backends retain their 512-row admission bound.
    let admitted = match backend {
        seismic::BackendName::Cuda | seismic::BackendName::Metal => MAX_CLASS_ROWS,
        _ => 512,
    };
    if max_launch_rows > admitted {
        return Err(ExecutionPlanningError::LaunchRows {
            required: max_launch_rows,
            admitted,
        });
    }
    if model.exported_logits_rows > max_launch_rows {
        return Err(ExecutionPlanningError::LogitsRows {
            required: model.exported_logits_rows,
            admitted: max_launch_rows,
        });
    }
    // A CPU launch completes during its submission, so a queued successor
    // would run before the owner could apply a cancellation, stop or
    // admission, and it overlaps nothing.
    let lookahead = model.lookahead && backend != seismic::BackendName::Cpu;
    Ok(ResourceLimits {
        max_launch_rows,
        max_prefill_rows: service.prefill_tokens(),
        max_launch_slots: service.steps().launch_slots(),
        max_selected_rows: service.selection_bound(),
        max_drafting_slots: service.selection_bound(),
        exported_logits_rows: model.exported_logits_rows,
        max_images_per_request: perchcore_artifacts::MAX_IMAGES_PER_REQUEST,
        max_image_cells: image_cells,
        lookahead,
        // One launch until the load's chain is planned beside its weights
        // (`ExecutionPlanDraft::with_bank`).
        chain_capacity: std::num::NonZeroUsize::MIN,
        conversations: service.conversations,
    })
}

/// Unified `P >= 1` mesh execution plan combining per-rank device selections,
/// [`MeshBudget`], cost-model [`perchcore_cost_model::PlacementPlan`], derived
/// [`perchcore_executor::MeshShardPlan`], and for `P == 1` its [`ChargedDraft`]
/// (`None` for `P >= 2`, where each rank plans its own sliced shard so models
/// that fit only in aggregate across GPUs never fail unsliced rank-0 planning).
pub struct MeshExecutionPlan<C: HeldCharge> {
    pub devices: Vec<SelectedDevice>,
    pub budget: perchcore_executor::MeshBudget,
    pub placement: perchcore_cost_model::PlacementPlan,
    pub shards: perchcore_executor::MeshShardPlan,
    /// Per-active-rank runtime/workspace/graph overhead bytes deducted before
    /// `solve_placement` (ordered identically to `devices`).
    pub per_rank_overhead_bytes: Vec<u64>,
    /// Mandatory per-rank streamed `ExpertBank` floor allocation bytes when
    /// `placement.streamed_experts` is `true` (`0` otherwise).
    pub min_streamed_bank_bytes: u64,
    pub primary_draft: Option<ChargedDraft<C>>,
}

fn selector_tie_key(selector: seismic::ExecutorSelector) -> (u8, u64, [u8; 16]) {
    match selector {
        seismic::ExecutorSelector::Cuda { uuid } => (0, 0, uuid),
        seismic::ExecutorSelector::Metal { registry_id } => (1, registry_id, [0; 16]),
        seismic::ExecutorSelector::Vulkan { uuid } => (2, 0, uuid),
        seismic::ExecutorSelector::HostCpu => (3, 0, [0; 16]),
    }
}

fn physical_tie_key<'a>(
    topology: &'a seismic::DeviceTopology,
    ex: &seismic::Executor,
) -> (Option<&'a seismic::PhysicalIdentity>, (u8, u64, [u8; 16])) {
    (
        topology
            .physical_device(ex.physical())
            .map(seismic::PhysicalDevice::identity),
        selector_tie_key(ex.selector()),
    )
}

fn auto_mesh_backend_rank(b: seismic::BackendName) -> u8 {
    match b {
        seismic::BackendName::Cuda => 3,
        seismic::BackendName::Metal => 2,
        seismic::BackendName::Vulkan => 1,
        seismic::BackendName::Cpu => 0,
    }
}

fn auto_mesh_cap_score(ex: &seismic::Executor) -> (u64, u64, u8) {
    let props = ex
        .properties()
        .map(|p| seismic::device::UniversalGpuProperties::of(&p))
        .unwrap_or_else(|| seismic::device::UniversalGpuProperties::floor(ex.backend()));
    let units = props.units.max(1) as f64;
    let (bw_per_unit, flops_per_unit) = estimated_unit_rates(ex.backend(), ex.kind());
    (
        (units * flops_per_unit) as u64,
        (units * bw_per_unit) as u64,
        auto_mesh_backend_rank(ex.backend()),
    )
}

/// Deterministic ordered selectors for `DeviceSelection::AutoMesh` over `topology`.
/// Ties on capability score and device name break by stable physical identity
/// (`PhysicalIdentity`), then selector identity, never by discovery/probe order.
pub(crate) fn auto_mesh_selectors(
    topology: &seismic::DeviceTopology,
    backend: Option<seismic::BackendName>,
) -> Vec<seismic::ExecutorSelector> {
    let mut by_physical: std::collections::BTreeMap<
        Option<&seismic::PhysicalIdentity>,
        &seismic::Executor,
    > = std::collections::BTreeMap::new();
    for ex in topology.executors().iter().filter(|ex| {
        if platform::unusable_reason(ex).is_some() {
            return false;
        }
        match backend {
            Some(b) => {
                ex.backend() == b
                    && matches!(
                        ex.kind(),
                        seismic::ExecutorKind::DiscreteGpu | seismic::ExecutorKind::IntegratedGpu
                    )
            }
            None => ex.kind() == seismic::ExecutorKind::DiscreteGpu,
        }
    }) {
        let phys_id = topology
            .physical_device(ex.physical())
            .map(seismic::PhysicalDevice::identity);
        // Prefer the highest-priority native backend per physical GPU (e.g. CUDA
        // over Vulkan for the same NVIDIA GPU), breaking ties deterministically.
        let preference = |cand: &seismic::Executor| {
            (
                auto_mesh_backend_rank(cand.backend()),
                std::cmp::Reverse(selector_tie_key(cand.selector())),
            )
        };
        by_physical
            .entry(phys_id)
            .and_modify(|prev| {
                if preference(ex) > preference(prev) {
                    *prev = ex;
                }
            })
            .or_insert(ex);
    }
    let mut gpus: Vec<&seismic::Executor> = by_physical.into_values().collect();
    gpus.sort_by(|a, b| {
        (a.kind() != seismic::ExecutorKind::DiscreteGpu)
            .cmp(&(b.kind() != seismic::ExecutorKind::DiscreteGpu))
            .then_with(|| auto_mesh_cap_score(b).cmp(&auto_mesh_cap_score(a)))
            .then_with(|| a.name().cmp(b.name()))
            .then_with(|| physical_tie_key(topology, a).cmp(&physical_tie_key(topology, b)))
    });
    gpus.into_iter().map(|ex| ex.selector()).collect()
}

/// Resolve explicit `DeviceSelection::Mesh` selectors against `topology`,
/// rejecting duplicate or cross-backend aliases of the same physical device
/// (e.g. CUDA + Vulkan handles on one GPU) BEFORE any capacity pricing.
pub(crate) fn resolve_explicit_mesh_executors(
    topology: &seismic::DeviceTopology,
    path: perchcore_executor::ExecutionPath,
    selectors: &[seismic::ExecutorSelector],
) -> Result<Vec<seismic::Executor>, PlatformError> {
    let mut resolved = Vec::with_capacity(selectors.len());
    let mut seen_physical: Vec<(
        seismic::PhysicalDeviceId,
        Option<seismic::PhysicalIdentity>,
        seismic::ExecutorSelector,
    )> = Vec::with_capacity(selectors.len());

    for &selector in selectors {
        let ex = platform::select(topology, path, platform::DeviceRequest::Selector(selector))
            .map_err(PlatformError::Selection)?;
        let phys_id = ex.physical();
        let phys_identity = topology
            .physical_device(phys_id)
            .map(|p| p.identity().clone());
        if let Some((_, _, prior)) = seen_physical.iter().find(|(id, ident, _)| {
            *id == phys_id
                || (phys_identity.is_some() && *ident == phys_identity)
        }) {
            let phys_desc = phys_identity
                .as_ref()
                .map(ToString::to_string)
                .unwrap_or_else(|| format!("{phys_id:?}"));
            return Err(PlatformError::Selection(platform::SelectionError::NoCandidate {
                path,
                request: platform::DeviceRequest::Selector(selector),
                evidence: vec![format!(
                    "explicit mesh selectors {prior} and {selector} alias the same physical device ({phys_desc})"
                )],
            }));
        }
        seen_physical.push((phys_id, phys_identity, selector));
        resolved.push(ex);
    }
    Ok(resolved)
}

/// Select all participating devices for `selection` (`P >= 1`).
pub fn select_mesh_devices_for(
    catalog: &Devices,
    path: perchcore_executor::ExecutionPath,
    selection: &crate::options::DeviceSelection,
    fallback_request: platform::DeviceRequest,
    release: &platform::ReleaseRate,
    kernel_cache: Option<&std::path::Path>,
) -> Result<Vec<SelectedDevice>, PlatformError> {
    use crate::options::DeviceSelection;
    let select_one = |request: platform::DeviceRequest| {
        platform::select_recorded(catalog, path, request, release, kernel_cache)
    };
    match selection {
        DeviceSelection::Single(request) => Ok(vec![select_one(*request)?]),
        DeviceSelection::Mesh(selectors) => {
            if selectors.is_empty() {
                return Ok(vec![select_one(fallback_request)?]);
            }
            let topology = catalog.topology();
            let executors = resolve_explicit_mesh_executors(&topology, path, selectors)?;
            let mut out = Vec::with_capacity(executors.len());
            for ex in executors {
                out.push(select_one(platform::DeviceRequest::Selector(ex.selector()))?);
            }
            Ok(out)
        }
        DeviceSelection::AutoMesh { backend } => {
            let topology = catalog.topology();
            let selectors = auto_mesh_selectors(&topology, *backend);
            if selectors.is_empty() {
                return Ok(vec![select_one(fallback_request)?]);
            }
            let mut out = Vec::with_capacity(selectors.len());
            for selector in selectors {
                out.push(select_one(platform::DeviceRequest::Selector(selector))?);
            }
            Ok(out)
        }
    }
}

/// Select all participating devices for `manifest.device_selection` (`P >= 1`).
pub fn select_mesh_devices(
    catalog: &Devices,
    manifest: &ExecutionManifest,
) -> Result<Vec<SelectedDevice>, PlatformError> {
    select_mesh_devices_for(
        catalog,
        manifest.path,
        &manifest.device_selection,
        manifest.device,
        &manifest.release,
        manifest.kernel_cache.as_deref(),
    )
}

/// Candidate ordered device subsets for multi-device link probing and
/// read-only topology-derived link curves.
///
/// - Explicit `Mesh` (`auto_mesh == false`) exposes only the exact ordered
///   group `[0, 1, ..., device_count - 1]`.
/// - `AutoMesh` (`auto_mesh == true`) enumerates viable `k`-of-`N` ordered
///   subsets (`2..=N`) so `solve_placement` can select the optimal subset size
///   (`P = 1, 2, ..., N`) and survive partial link probe failures.
pub(crate) fn candidate_mesh_groups(device_count: usize, auto_mesh: bool) -> Vec<Vec<usize>> {
    if device_count < 2 {
        return Vec::new();
    }
    if !auto_mesh || device_count == 2 {
        return vec![(0..device_count).collect()];
    }
    fn push_subsets(
        start: usize,
        n: usize,
        target_len: usize,
        cur: &mut Vec<usize>,
        out: &mut Vec<Vec<usize>>,
    ) {
        if cur.len() == target_len {
            out.push(cur.clone());
            return;
        }
        let remaining = target_len - cur.len();
        if start + remaining > n {
            return;
        }
        for idx in start..=(n - remaining) {
            cur.push(idx);
            push_subsets(idx + 1, n, target_len, cur, out);
            cur.pop();
        }
    }
    let mut groups = Vec::new();
    let mut cur = Vec::with_capacity(device_count);
    if device_count <= 6 {
        for len in 2..=device_count {
            push_subsets(0, device_count, len, &mut cur, &mut groups);
        }
    } else {
        push_subsets(0, device_count, 2, &mut cur, &mut groups);
        push_subsets(0, device_count, 3, &mut cur, &mut groups);
        for len in 4..=device_count {
            groups.push((0..len).collect());
        }
    }
    groups
}

/// Discover the strongest GPU-to-GPU interconnect reported by `topology` among `selected`.
pub fn topology_interconnect(
    topology: &seismic::DeviceTopology,
    selected: &[SelectedDevice],
) -> Option<seismic::InterconnectKind> {
    if selected.len() < 2 {
        return None;
    }
    let selected_ids: Vec<seismic::ExecutorId> = selected.iter().map(|s| s.info.id()).collect();
    let selected_stores: Vec<seismic::StoreId> = selected
        .iter()
        .filter_map(|s| {
            s.info
                .paths(seismic::Contract::DeviceOnly)
                .first()
                .and_then(|id| topology.access_path(*id))
                .map(seismic::AccessPath::store)
        })
        .collect();
    let mut best: Option<seismic::InterconnectKind> = None;
    for path in topology.transfer_paths() {
        let within_subset = selected_stores.len() < 2
            || (path.from() != path.to()
                && selected_stores.contains(&path.from())
                && selected_stores.contains(&path.to()));
        if within_subset && selected_ids.contains(&path.by()) {
            if let Some(kind) = path.interconnect() {
                best = Some(match (best, kind) {
                    (Some(seismic::InterconnectKind::NvLink), _)
                    | (_, seismic::InterconnectKind::NvLink) => seismic::InterconnectKind::NvLink,
                    (Some(seismic::InterconnectKind::PcieP2p), _)
                    | (_, seismic::InterconnectKind::PcieP2p) => seismic::InterconnectKind::PcieP2p,
                    _ => seismic::InterconnectKind::HostStaged,
                });
            }
        }
    }
    best.or(Some(seismic::InterconnectKind::HostStaged))
}

/// Derive a physics-scaled two-regime read-only [`perchcore_cost_model::LinkCurve`]
/// for a collective across `rank_count >= 2` ranks over `kind`.
///
/// Accounts for ring/tree hop latency scaling `(P - 1)` and algorithmic ring
/// bandwidth efficiency `P / (2 * (P - 1))`, plus shared host-bus contention
/// (`2 / P`) on host-staged PCIe fabrics.
pub fn topology_link_curve(
    kind: seismic::InterconnectKind,
    rank_count: usize,
) -> perchcore_cost_model::LinkCurve {
    use perchcore_cost_model::{
        InterconnectKind as CostInterconnect, LinkCurve, LinkRegime, LINK_REGIME_CROSSOVER_BYTES,
    };
    let p = rank_count.max(2) as f64;
    let ring_eff = p / (2.0 * (p - 1.0));
    match kind {
        seismic::InterconnectKind::NvLink => {
            let lat = 4e-6 * (1.0 + 0.5 * (p - 2.0));
            let bw = 200e9 * ring_eff;
            let submit = 8e-6 * (1.0 + 0.25 * (p - 2.0));
            LinkCurve::single_regime(CostInterconnect::NvLink, lat, bw, submit)
        }
        seismic::InterconnectKind::PcieP2p => {
            let dec_lat = 14e-6 * (p - 1.0);
            let dec_bw = 20e9 * ring_eff;
            let pre_lat = 18e-6 * (p - 1.0);
            let pre_bw = 24e9 * ring_eff;
            let submit = 15e-6 * (p / 2.0);
            LinkCurve::two_regime(
                CostInterconnect::PcieP2p,
                LINK_REGIME_CROSSOVER_BYTES,
                LinkRegime::new(dec_lat, dec_bw),
                LinkRegime::new(pre_lat, pre_bw),
                submit,
            )
        }
        seismic::InterconnectKind::HostStaged => {
            let host_share = 2.0 / p;
            let dec_lat = 20e-6 * (p - 1.0);
            let dec_bw = 12e9 * host_share;
            let pre_lat = 24e-6 * (p - 1.0);
            let pre_bw = 14e9 * host_share;
            let submit = 18e-6 * (p / 2.0);
            LinkCurve::two_regime(
                CostInterconnect::HostStaged,
                LINK_REGIME_CROSSOVER_BYTES,
                LinkRegime::new(dec_lat, dec_bw),
                LinkRegime::new(pre_lat, pre_bw),
                submit,
            )
        }
    }
}

/// Build read-only topology-derived link curves (opening no device) for preview and assessment.
///
/// When `auto_mesh` is `true`, enumerates `k`-of-`N` candidate subsets (`2..=N`)
/// via [`candidate_mesh_groups`] with per-subset interconnect detection and
/// rank-scaled [`topology_link_curve`]s so `solve_placement` compares `P = 1..=N`.
pub fn topology_group_links_for(
    topology: &seismic::DeviceTopology,
    selected: &[SelectedDevice],
    auto_mesh: bool,
) -> std::collections::BTreeMap<Vec<usize>, perchcore_cost_model::LinkCurve> {
    let mut out = std::collections::BTreeMap::new();
    for group in candidate_mesh_groups(selected.len(), auto_mesh) {
        let sub_selected: Vec<SelectedDevice> =
            group.iter().map(|&idx| selected[idx].clone()).collect();
        let kind = topology_interconnect(topology, &sub_selected)
            .unwrap_or(seismic::InterconnectKind::HostStaged);
        out.insert(group.clone(), topology_link_curve(kind, group.len()));
    }
    out
}

/// Build read-only topology-derived link curve for the full explicit group `[0..selected.len()]`.
pub fn topology_group_links(
    topology: &seismic::DeviceTopology,
    selected: &[SelectedDevice],
) -> std::collections::BTreeMap<Vec<usize>, perchcore_cost_model::LinkCurve> {
    topology_group_links_for(topology, selected, false)
}

/// Integer weight-share percentages (summing to 100) for a per-rank byte vector.
/// Returns an empty vector for single-device placements (`weights.len() <= 1`).
pub fn split_percents_from_bytes(weights: &[u64]) -> Vec<u8> {
    if weights.len() <= 1 {
        return Vec::new();
    }
    let total: u128 = weights.iter().map(|&b| u128::from(b)).sum();
    if total == 0 {
        let base = (100usize / weights.len()) as u8;
        let rem = 100usize % weights.len();
        return (0..weights.len())
            .map(|i| base + u8::from(i < rem))
            .collect();
    }
    let mut floors: Vec<u8> = Vec::with_capacity(weights.len());
    let mut remainders: Vec<(usize, u128)> = Vec::with_capacity(weights.len());
    let mut sum: u16 = 0;
    for (idx, &bytes) in weights.iter().enumerate() {
        let scaled = u128::from(bytes) * 100;
        let floor = (scaled / total) as u8;
        let rem = scaled % total;
        floors.push(floor);
        remainders.push((idx, rem));
        sum += u16::from(floor);
    }
    remainders.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut leftover = 100u16.saturating_sub(sum) as usize;
    for (idx, _) in remainders {
        if leftover == 0 {
            break;
        }
        floors[idx] = floors[idx].saturating_add(1);
        leftover -= 1;
    }
    floors
}

/// Integer weight-share percentages (summing to 100) for a multi-device [`PlacementPlan`].
/// Returns an empty vector for single-device placements.
pub fn split_percents(placement: &perchcore_cost_model::PlacementPlan) -> Vec<u8> {
    split_percents_from_bytes(&placement.device_weight_bytes)
}

/// Short explanation when multiple GPUs were available to the load, yet the placement
/// solver kept it on a single GPU.
pub fn single_gpu_fallback_reason(
    candidate_count: usize,
    placement: &perchcore_cost_model::PlacementPlan,
    interconnect: Option<seismic::InterconnectKind>,
) -> Option<String> {
    single_gpu_fallback_reason_for(candidate_count, placement, interconnect, None)
}

/// Short explanation when multiple GPUs were available to the load, yet the load
/// runs on a single GPU — either because the model's decoder output form is not
/// supported for sharded multi-device execution (`unsupported_output_form`), or
/// because the placement solver preferred a single GPU.
pub fn single_gpu_fallback_reason_for(
    candidate_count: usize,
    placement: &perchcore_cost_model::PlacementPlan,
    interconnect: Option<seismic::InterconnectKind>,
    unsupported_output_form: Option<&'static str>,
) -> Option<String> {
    if candidate_count < 2 || !placement.is_single_device() {
        return None;
    }
    let gpu_num = placement.rank0_device() + 1;
    if let Some(form) = unsupported_output_form {
        return Some(format!(
            "Running on GPU {gpu_num}. Multi-GPU sharding is not supported for {form} models."
        ));
    }
    let link_name = match interconnect {
        Some(seismic::InterconnectKind::NvLink) => "NVLink",
        Some(seismic::InterconnectKind::PcieP2p) => "PCIe P2P",
        Some(seismic::InterconnectKind::HostStaged) | None => "PCIe",
    };
    if placement.break_even.single_gpu_fits {
        Some(format!(
            "Fits on GPU {gpu_num}. Splitting over {link_name} would be slower."
        ))
    } else {
        Some(format!("Running on GPU {gpu_num}."))
    }
}

/// Compute the actual effective bytes per weight element from `package`'s
/// admitted target tensor directory (total tensor `nbytes` / total tensor
/// elements), returning `None` if the directory has no non-empty tensors.
pub fn weight_bytes_per_elem_from_package(
    package: &perchcore_artifacts::PackageManifest,
) -> Option<f64> {
    let mut total_bytes: u128 = 0;
    let mut total_elems: u128 = 0;
    for t in &package.target.tensors {
        if t.nbytes == 0 {
            continue;
        }
        let elems: u128 = t
            .shape
            .iter()
            .copied()
            .fold(1u128, |acc, d| acc.saturating_mul(u128::from(d)));
        if elems == 0 {
            continue;
        }
        total_bytes = total_bytes.saturating_add(u128::from(t.nbytes));
        total_elems = total_elems.saturating_add(elems);
    }
    if total_bytes == 0 || total_elems == 0 {
        return None;
    }
    let ratio = (total_bytes as f64) / (total_elems as f64);
    (ratio.is_finite() && ratio > 0.0).then_some(ratio)
}

type WeightStorageKey<'a> = (&'a str, &'a [perchcore_family_contracts::ImportTransform]);

fn descriptor_key(w: &perchcore_family_contracts::WeightDescriptor) -> WeightStorageKey<'_> {
    (w.name.as_str(), w.transforms.as_slice())
}

fn attention_storage_keys(
    attn: &perchcore_family_contracts::Attention,
) -> [WeightStorageKey<'_>; 2] {
    let q = match &attn.query {
        perchcore_family_contracts::QueryProjection::Full(w) => descriptor_key(w),
        perchcore_family_contracts::QueryProjection::LowRank { up, .. } => descriptor_key(up),
    };
    let o = match &attn.output {
        perchcore_family_contracts::OutputProjection::Full(w) => descriptor_key(w),
        perchcore_family_contracts::OutputProjection::GroupedLowRank { b, .. } => descriptor_key(b),
    };
    [q, o]
}

fn attention_layer_geometry(
    attn: &perchcore_family_contracts::Attention,
) -> perchcore_cost_model::AttentionLayerGeometry {
    let (query_row_stride, query_keys_absorbed) = match &attn.query_keys {
        perchcore_family_contracts::QueryKeys::Direct => {
            let mult = if matches!(
                attn.gate,
                perchcore_family_contracts::AttentionGate::Interleaved { .. }
            ) {
                2
            } else {
                1
            };
            (attn.width.saturating_mul(mult), false)
        }
        perchcore_family_contracts::QueryKeys::Absorbed { width, .. } => (*width, true),
    };
    let grouped_output = match &attn.output {
        perchcore_family_contracts::OutputProjection::Full(_) => None,
        perchcore_family_contracts::OutputProjection::GroupedLowRank { groups, rank, .. } => {
            Some((*groups, *rank))
        }
    };
    perchcore_cost_model::AttentionLayerGeometry {
        q_heads: attn.heads,
        kv_heads: attn.kv_heads,
        head_dim: attn.width,
        query_row_stride,
        query_keys_absorbed,
        grouped_output,
    }
}

fn visit_operator<'a>(
    op: &'a perchcore_family_contracts::Operator,
    visit: &mut impl FnMut(&'a perchcore_family_contracts::Operator),
) {
    match op {
        perchcore_family_contracts::Operator::Parallel(branches) => {
            for branch in branches {
                visit_operator(&branch.op, visit);
            }
        }
        other => visit(other),
    }
}

fn visit_block_operators<'a>(
    block: &'a perchcore_family_contracts::Block,
    mut f: impl FnMut(&'a perchcore_family_contracts::Operator),
) {
    for sublayer in &block.sublayers {
        visit_operator(&sublayer.op, &mut f);
    }
}

/// Derive a cost-model [`perchcore_cost_model::ModelGeometry`] from
/// `definition` and an effective `weight_bytes_per_elem`.
pub fn model_geometry_from_definition(
    definition: &perchcore_family_contracts::ModelDefinition,
    weight_bytes_per_elem: f64,
) -> perchcore_cost_model::ModelGeometry {
    use std::collections::HashSet;

    let decoder = &definition.decoder;
    let hidden = decoder.hidden;
    let layers = decoder.blocks.len().max(1) as u64;
    let vocab = decoder.vocabulary;
    let mut distinct_attn: Vec<perchcore_cost_model::AttentionLayerGeometry> = Vec::new();
    let mut dense_ffn_intermediate: Option<u64> = None;
    let mut dense_ffn_matrices: u64 = 3;
    let mut dense_ffn_layers = 0u64;
    let mut routed: Option<&perchcore_family_contracts::RoutedFfn> = None;
    let mut attn_layers = 0u64;
    let mut ffn_layers = 0u64;
    for block in &decoder.blocks {
        let mut block_has_attn = false;
        let mut block_has_dense_ffn = false;
        let mut block_has_ffn = false;
        visit_block_operators(block, |op| match op {
            perchcore_family_contracts::Operator::Attention(attn) => {
                block_has_attn = true;
                let spec = attention_layer_geometry(attn);
                if !distinct_attn.contains(&spec) {
                    distinct_attn.push(spec);
                }
            }
            perchcore_family_contracts::Operator::DenseFfn(dense) => {
                block_has_dense_ffn = true;
                block_has_ffn = true;
                if dense_ffn_intermediate.is_none() {
                    dense_ffn_intermediate = Some(dense.intermediate);
                    dense_ffn_matrices = match dense.up {
                        perchcore_family_contracts::FeedForwardUp::Plain { .. } => 2,
                        perchcore_family_contracts::FeedForwardUp::Gated { .. } => 3,
                    };
                }
            }
            perchcore_family_contracts::Operator::RoutedFfn(r) => {
                block_has_ffn = true;
                if routed.is_none() {
                    routed = Some(r);
                }
            }
            _ => {}
        });
        if block_has_attn {
            attn_layers += 1;
        }
        if block_has_dense_ffn {
            dense_ffn_layers += 1;
        }
        if block_has_ffn {
            ffn_layers += 1;
        }
    }
    let (q_heads, kv_heads, head_dim) = distinct_attn
        .first()
        .map(|a| (a.q_heads, a.kv_heads, a.head_dim))
        .unwrap_or((1, 1, hidden));
    let ffn_intermediate = dense_ffn_intermediate.unwrap_or_else(|| {
        if routed.is_some() {
            0
        } else {
            hidden.saturating_mul(4)
        }
    });
    let avg_ar_per_layer = ((attn_layers + ffn_layers).div_ceil(layers)).clamp(1, 2);
    let mut geom = perchcore_cost_model::ModelGeometry::dense(
        hidden,
        ffn_intermediate,
        kv_heads,
        q_heads,
        layers,
        vocab,
        weight_bytes_per_elem,
        perchcore_executor::mesh::UNIVERSAL_K_ALIGN,
    );
    geom.allreduces_per_layer = avg_ar_per_layer;
    geom.head_dim = Some(head_dim);
    geom.attention_layers = distinct_attn;
    geom.tied_embeddings = decoder.exit.output.name == decoder.entry.embedding.name;
    geom.ffn_matrices = dense_ffn_matrices;
    if let Some(r) = routed {
        let expert_matrices = match r.expert_up {
            perchcore_family_contracts::FeedForwardUp::Plain { .. } => 2u64,
            perchcore_family_contracts::FeedForwardUp::Gated { .. } => 3u64,
        };
        let expert_hidden = r.expert_hidden(hidden);
        let mut moe = perchcore_cost_model::MoeGeometry::resident(
            r.experts,
            r.selected,
            expert_hidden,
            r.intermediate,
            weight_bytes_per_elem,
        );
        moe.expert_matrices = expert_matrices;
        moe.latent_width = r.latent.as_ref().map_or(0, |l| l.width);
        moe.expert_bytes = ((expert_matrices as f64
            * expert_hidden as f64
            * r.intermediate as f64
            * weight_bytes_per_elem)
            .ceil() as u64)
            .max(1);
        geom.moe = Some(moe);
        if let Some(shared) = &r.shared {
            geom.moe_shared_intermediate = shared.intermediate;
            geom.moe_shared_matrices = match shared.up {
                perchcore_family_contracts::FeedForwardUp::Plain { .. } => 2,
                perchcore_family_contracts::FeedForwardUp::Gated { .. } => 3,
            };
        } else {
            geom.moe_shared_intermediate = 0;
        }
        if dense_ffn_layers > 0 {
            geom.dense_ffn_layers = Some(dense_ffn_layers);
        }
    }
    let mut seen_mixer_blocks: HashSet<Vec<WeightStorageKey<'_>>> = HashSet::new();
    let mut seen_dense_ffn_blocks: HashSet<Vec<WeightStorageKey<'_>>> = HashSet::new();
    let mut seen_routed_ffn_blocks: HashSet<Vec<WeightStorageKey<'_>>> = HashSet::new();
    let mut seen_shared_ffn_blocks: HashSet<Vec<WeightStorageKey<'_>>> = HashSet::new();
    let mut seen_recurrent_weights: HashSet<WeightStorageKey<'_>> = HashSet::new();

    let mut rec_layers = 0u64;
    let mut rec_first: Option<(u64, u64, u64, u64, u64, bool, bool, bool)> = None;
    let mut rec_uniform = true;
    let mut total_sharded_weight_bytes = 0u64;
    let mut step_sharded_weight_bytes = 0u64;
    let mut total_sharded_state_bytes = 0u64;
    let mut total_state_flops_per_row = 0u64;
    for block in &decoder.blocks {
        let mut block_mixers: Vec<WeightStorageKey<'_>> = Vec::new();
        let mut block_dense_ffn: Vec<WeightStorageKey<'_>> = Vec::new();
        let mut block_routed_ffn: Vec<WeightStorageKey<'_>> = Vec::new();
        let mut block_shared_ffn: Vec<WeightStorageKey<'_>> = Vec::new();

        for sub in &block.sublayers {
            visit_operator(&sub.op, &mut |op| match op {
                perchcore_family_contracts::Operator::Attention(attn) => {
                    block_mixers.extend_from_slice(&attention_storage_keys(attn));
                }
                perchcore_family_contracts::Operator::ShortConv(conv) => {
                    block_mixers.push(descriptor_key(&conv.output));
                }
                perchcore_family_contracts::Operator::StateSpace(ssm) => {
                    block_mixers.push(descriptor_key(&ssm.output));
                }
                perchcore_family_contracts::Operator::DenseFfn(dense) => {
                    block_dense_ffn.push(descriptor_key(&dense.down));
                }
                perchcore_family_contracts::Operator::RoutedFfn(r) => {
                    block_routed_ffn.push(descriptor_key(&r.expert_down));
                    if let Some(shared) = &r.shared {
                        block_shared_ffn.push(descriptor_key(&shared.down));
                    }
                }
                perchcore_family_contracts::Operator::GatedDelta(delta) => {
                    let delta_key = descriptor_key(&delta.output);
                    block_mixers.push(delta_key);
                    rec_layers += 1;
                    let tiled = matches!(
                        delta.head_mapping,
                        perchcore_family_contracts::RecurrentHeadMapping::Tiled
                    );
                    let per_channel_decay = matches!(
                        delta.decay,
                        perchcore_family_contracts::RecurrentDecay::PerChannel { .. }
                    );
                    let low_rank_gate = matches!(
                        delta.output_gate.projection,
                        perchcore_family_contracts::GateProjection::LowRank(_)
                    );
                    let dk = delta.width;
                    let dv = delta.value_width();
                    let p_steps = delta.householder_steps;
                    let sig = (
                        delta.key_heads,
                        delta.value_heads,
                        dk,
                        dv,
                        p_steps,
                        tiled,
                        per_channel_decay,
                        low_rank_gate,
                    );
                    if let Some(first) = rec_first {
                        if first != sig {
                            rec_uniform = false;
                        }
                    } else {
                        rec_first = Some(sig);
                    }
                    let v_ch = delta.value_heads * dv;
                    let k_ch = delta.key_heads * dk;
                    // Sharded Q + P*K (Grouped only) + P*V + output + P*beta.
                    let qk_params = if tiled { 0 } else { (1 + p_steps) * k_ch * hidden };
                    let mut layer_sharded_params = qk_params
                        + p_steps * v_ch * hidden
                        + hidden * v_ch
                        + p_steps * delta.value_heads * hidden;
                    // Actual gate projection shape: Full `[NV*DV, H]` vs LowRank up `[NV*DV, rank]`.
                    layer_sharded_params += match &delta.output_gate.projection {
                        perchcore_family_contracts::GateProjection::Full(_) => v_ch * hidden,
                        perchcore_family_contracts::GateProjection::LowRank(lr) => {
                            lr.up.shape.iter().copied().product::<u64>()
                        }
                    };
                    // Actual decay projection shape: PerHead alpha `[NV, H]` vs PerChannel up `[NV*DV, rank]`.
                    layer_sharded_params += match &delta.decay {
                        perchcore_family_contracts::RecurrentDecay::PerHead { .. } => {
                            delta.value_heads * hidden
                        }
                        perchcore_family_contracts::RecurrentDecay::PerChannel {
                            projection,
                            ..
                        } => projection.up.shape.iter().copied().product::<u64>(),
                    };
                    let layer_w_bytes =
                        ((layer_sharded_params as f64) * weight_bytes_per_elem).round() as u64;
                    let layer_s_bytes = (delta.value_heads * dv * dk
                        + p_steps * v_ch * delta.convolution_width)
                        * 4;
                    let layer_s_flops = p_steps * 2 * delta.value_heads * dv * dk;
                    step_sharded_weight_bytes =
                        step_sharded_weight_bytes.saturating_add(layer_w_bytes);
                    if seen_recurrent_weights.insert(delta_key) {
                        total_sharded_weight_bytes =
                            total_sharded_weight_bytes.saturating_add(layer_w_bytes);
                    }
                    total_sharded_state_bytes =
                        total_sharded_state_bytes.saturating_add(layer_s_bytes);
                    total_state_flops_per_row =
                        total_state_flops_per_row.saturating_add(layer_s_flops);
                }
                _ => {}
            });
        }

        if !block_mixers.is_empty() {
            seen_mixer_blocks.insert(block_mixers);
        }
        if !block_dense_ffn.is_empty() {
            seen_dense_ffn_blocks.insert(block_dense_ffn);
        }
        if !block_routed_ffn.is_empty() {
            seen_routed_ffn_blocks.insert(block_routed_ffn);
        }
        if !block_shared_ffn.is_empty() {
            seen_shared_ffn_blocks.insert(block_shared_ffn);
        }
    }
    let unique_attention_layers = if seen_mixer_blocks.is_empty() {
        layers
    } else {
        seen_mixer_blocks.len() as u64
    };
    let unique_dense_ffn_layers =
        if seen_dense_ffn_blocks.is_empty() && seen_routed_ffn_blocks.is_empty() {
            layers
        } else {
            seen_dense_ffn_blocks.len() as u64
        };
    let unique_moe_routed_layers = seen_routed_ffn_blocks.len() as u64;
    let unique_moe_shared_layers = seen_shared_ffn_blocks.len() as u64;
    let needs_physical_counts = unique_attention_layers != layers
        || unique_dense_ffn_layers != layers
        || (routed.is_some() && unique_moe_routed_layers != layers)
        || (geom.moe_shared_intermediate > 0 && unique_moe_shared_layers != layers);
    if needs_physical_counts {
        geom.physical_weight_layers = Some(perchcore_cost_model::PhysicalWeightLayers {
            attention: unique_attention_layers,
            ffn: unique_dense_ffn_layers,
            moe_routed: unique_moe_routed_layers,
            moe_shared: unique_moe_shared_layers,
        });
    }
    if let Some((key_heads, value_heads, width, value_width, householder_steps, tiled, _, _)) =
        rec_first
    {
        geom.recurrent = Some(perchcore_cost_model::RecurrentGeometry {
            layers: rec_layers,
            key_heads,
            value_heads,
            width,
            value_width: (value_width != width).then_some(value_width),
            householder_steps: (householder_steps != 1).then_some(householder_steps),
            tiled,
            uniform: rec_uniform,
            total_sharded_weight_bytes,
            step_sharded_weight_bytes: (step_sharded_weight_bytes != total_sharded_weight_bytes)
                .then_some(step_sharded_weight_bytes),
            total_sharded_state_bytes,
            total_state_flops_per_row,
        });
    }
    geom
}

/// Estimated per-hardware-unit `(bandwidth_bytes_per_sec, flops_per_sec)` rates
/// used for capability estimation before measurements exist and for ordering
/// discrete GPUs during automatic mesh selection.
fn estimated_unit_rates(
    backend: seismic::BackendName,
    kind: seismic::ExecutorKind,
) -> (f64, f64) {
    match backend {
        seismic::BackendName::Cuda => match kind {
            seismic::ExecutorKind::DiscreteGpu => (10.5e9, 1.25e12),
            _ => (6.0e9, 0.6e12),
        },
        seismic::BackendName::Metal => (12.0e9, 0.7e12),
        seismic::BackendName::Vulkan => (9.0e9, 0.8e12),
        seismic::BackendName::Cpu => (8.0e9, 0.08e12),
    }
}

fn is_hyper_connection_weight(kind: perchcore_family_contracts::WeightKind) -> bool {
    use perchcore_family_contracts::WeightKind;
    matches!(
        kind,
        WeightKind::HyperConnectionNorm
            | WeightKind::HyperConnectionDown
            | WeightKind::HyperConnectionUp
            | WeightKind::HyperConnectionInject
            | WeightKind::HyperConnectionFunction
            | WeightKind::HyperConnectionBase
            | WeightKind::HyperConnectionScale
            | WeightKind::HyperConnectionRead
            | WeightKind::HyperConnectionWrite
            | WeightKind::HyperConnectionMix
            | WeightKind::ShortcutStreamRead
    )
}

/// Sum the stored tensor byte sizes backing `desc`, including any `ScaleBlocks`
/// grid and `AppendRows` parts (and each part's optional scale grid). Returns
/// `None` if any referenced tensor is absent or zero-sized, so callers fall
/// back cleanly rather than undercounting a split projection.
fn descriptor_tensor_bytes(
    desc: &perchcore_family_contracts::WeightDescriptor,
    tensor_bytes: &mut impl FnMut(&str) -> Option<u64>,
) -> Option<u64> {
    let mut total = tensor_bytes(desc.name.as_str()).filter(|&b| b > 0)?;
    for transform in &desc.transforms {
        match transform {
            perchcore_family_contracts::ImportTransform::ScaleBlocks { tensor, .. } => {
                total = total.saturating_add(tensor_bytes(tensor.as_str()).filter(|&b| b > 0)?);
            }
            perchcore_family_contracts::ImportTransform::AppendRows { parts } => {
                for part in parts {
                    total =
                        total.saturating_add(tensor_bytes(part.tensor.as_str()).filter(|&b| b > 0)?);
                    if let Some(grid) = &part.grid {
                        total =
                            total.saturating_add(tensor_bytes(grid.as_str()).filter(|&b| b > 0)?);
                    }
                }
            }
            _ => {}
        }
    }
    Some(total)
}

/// Replace parameter-average `GatedDelta` weight-byte estimates on `geom.recurrent`
/// with exact tensor byte sizes looked up via `tensor_bytes(name)` when all
/// sharded tensors of every `GatedDelta` layer resolve to non-zero byte sizes.
fn apply_exact_recurrent_weight_bytes(
    definition: &perchcore_family_contracts::ModelDefinition,
    geom: &mut perchcore_cost_model::ModelGeometry,
    mut tensor_bytes: impl FnMut(&str) -> Option<u64>,
) {
    use std::collections::HashSet;
    let Some(rec) = geom.recurrent.as_mut() else {
        return;
    };
    let mut seen: HashSet<WeightStorageKey<'_>> = HashSet::new();
    let mut total_bytes = 0u64;
    let mut step_bytes = 0u64;
    let mut all_resolved = true;
    let mut saw_any = false;
    for block in &definition.decoder.blocks {
        visit_block_operators(block, |op| {
            if let perchcore_family_contracts::Operator::GatedDelta(delta) = op {
                saw_any = true;
                let tiled = matches!(
                    delta.head_mapping,
                    perchcore_family_contracts::RecurrentHeadMapping::Tiled
                );
                let Some(qkv_full) =
                    descriptor_tensor_bytes(&delta.query_key_value, &mut tensor_bytes)
                else {
                    all_resolved = false;
                    return;
                };
                let qkv_bytes = if tiled {
                    let denom = delta.channels().unwrap_or(0);
                    let v_channels = delta
                        .householder_steps
                        .saturating_mul(delta.value_heads)
                        .saturating_mul(delta.value_width());
                    if denom == 0 {
                        0
                    } else {
                        ((u128::from(qkv_full) * u128::from(v_channels)) / u128::from(denom)) as u64
                    }
                } else {
                    qkv_full
                };
                let Some(out_bytes) = descriptor_tensor_bytes(&delta.output, &mut tensor_bytes)
                else {
                    all_resolved = false;
                    return;
                };
                let Some(beta_bytes) = descriptor_tensor_bytes(&delta.beta, &mut tensor_bytes)
                else {
                    all_resolved = false;
                    return;
                };
                let gate_desc = match &delta.output_gate.projection {
                    perchcore_family_contracts::GateProjection::Full(w) => w,
                    perchcore_family_contracts::GateProjection::LowRank(lr) => &lr.up,
                };
                let Some(gate_bytes) = descriptor_tensor_bytes(gate_desc, &mut tensor_bytes) else {
                    all_resolved = false;
                    return;
                };
                let decay_desc = match &delta.decay {
                    perchcore_family_contracts::RecurrentDecay::PerHead { alpha, .. } => alpha,
                    perchcore_family_contracts::RecurrentDecay::PerChannel {
                        projection, ..
                    } => &projection.up,
                };
                let Some(decay_bytes) = descriptor_tensor_bytes(decay_desc, &mut tensor_bytes)
                else {
                    all_resolved = false;
                    return;
                };
                let layer_bytes = qkv_bytes
                    .saturating_add(out_bytes)
                    .saturating_add(beta_bytes)
                    .saturating_add(gate_bytes)
                    .saturating_add(decay_bytes);
                if layer_bytes == 0 {
                    all_resolved = false;
                    return;
                }
                step_bytes = step_bytes.saturating_add(layer_bytes);
                if seen.insert(descriptor_key(&delta.output)) {
                    total_bytes = total_bytes.saturating_add(layer_bytes);
                }
            }
        });
    }
    if saw_any && all_resolved && total_bytes > 0 {
        rec.total_sharded_weight_bytes = total_bytes;
        rec.step_sharded_weight_bytes = (step_bytes != total_bytes).then_some(step_bytes);
    }
}

/// Derive a cost-model [`perchcore_cost_model::ModelGeometry`] from
/// `manifest.definition` and `manifest.package`, pricing non-routed decoder
/// matrices, routed experts, extra replicated MoE/HyperConnection weights,
/// exact `GatedDelta` sharded tensor bytes, and rank-0 auxiliary components
/// (drafter, vision projector) from actual tensor byte sizes rather than a
/// single diluted global average (and excluding streamed `NGramInput` host/SSD
/// tables from resident VRAM BPE).
pub fn model_geometry_from_manifest<'a>(
    definition: &'a perchcore_family_contracts::ModelDefinition,
    package: &perchcore_artifacts::PackageManifest,
) -> perchcore_cost_model::ModelGeometry {
    use std::collections::{HashMap, HashSet};

    let mut routed_names: HashSet<&str> = HashSet::new();
    let mut replicated_extra_names: HashSet<&str> = HashSet::new();
    let mut streamed_table_names: HashSet<&str> = HashSet::new();
    for block in &definition.decoder.blocks {
        visit_block_operators(block, |op| match op {
            perchcore_family_contracts::Operator::RoutedFfn(r) => {
                match &r.expert_up {
                    perchcore_family_contracts::FeedForwardUp::Gated { gate, up, .. } => {
                        routed_names.insert(gate.name.as_str());
                        routed_names.insert(up.name.as_str());
                    }
                    perchcore_family_contracts::FeedForwardUp::Plain { up, .. } => {
                        routed_names.insert(up.name.as_str());
                    }
                }
                routed_names.insert(r.expert_down.name.as_str());
                replicated_extra_names.insert(r.router.weight.name.as_str());
                if let perchcore_family_contracts::ExpertSelection::TopK {
                    bias: Some(b), ..
                } = &r.router.selection
                {
                    replicated_extra_names.insert(b.name.as_str());
                }
                if let Some(norm) = &r.expert_output_norm {
                    replicated_extra_names.insert(norm.weight.name.as_str());
                }
                if let Some(scale) = &r.expert_scale {
                    replicated_extra_names.insert(scale.name.as_str());
                }
                if let Some(latent) = &r.latent {
                    replicated_extra_names.insert(latent.down.name.as_str());
                    if let Some(norm) = &latent.norm {
                        replicated_extra_names.insert(norm.weight.name.as_str());
                    }
                    replicated_extra_names.insert(latent.up.name.as_str());
                }
                if let Some(shortcut) = &r.routed_input {
                    if let Some(read) = &shortcut.stream_read {
                        replicated_extra_names.insert(read.name.as_str());
                    }
                    replicated_extra_names.insert(shortcut.norm.weight.name.as_str());
                }
            }
            perchcore_family_contracts::Operator::NGramInput(ngram) => {
                // `NGramInput.table` is a streamed host/SSD `StoredTable`, never
                // resident in device VRAM.
                streamed_table_names.insert(ngram.table.name.as_str());
            }
            _ => {}
        });
    }
    let insert_low_rank_site = |site: &'a perchcore_family_contracts::LowRankGatedSite,
                                set: &mut HashSet<&'a str>| {
        set.insert(site.norm.weight.name.as_str());
        set.insert(site.down.name.as_str());
        set.insert(site.up.name.as_str());
        if let Some(inj) = &site.inject {
            set.insert(inj.name.as_str());
        }
    };
    let insert_hc_weights = |hc: &'a perchcore_family_contracts::HyperConnectionWeights,
                             set: &mut HashSet<&'a str>| {
        match hc {
            perchcore_family_contracts::HyperConnectionWeights::LowRankGated(site) => {
                insert_low_rank_site(site, set);
            }
            perchcore_family_contracts::HyperConnectionWeights::Sinkhorn(site) => {
                set.insert(site.function.name.as_str());
                set.insert(site.base.name.as_str());
                set.insert(site.scale.name.as_str());
            }
            perchcore_family_contracts::HyperConnectionWeights::Static(site) => {
                set.insert(site.read.name.as_str());
                set.insert(site.write.name.as_str());
                set.insert(site.mix.name.as_str());
            }
        }
    };
    for block in &definition.decoder.blocks {
        for sublayer in &block.sublayers {
            if let perchcore_family_contracts::InputNorm::HyperConnectionMix(hc_in) =
                &sublayer.input
            {
                insert_hc_weights(&hc_in.site, &mut replicated_extra_names);
            }
        }
    }
    if let perchcore_family_contracts::ExitNorm::HyperConnectionHead(hc_exit) =
        &definition.decoder.exit.norm
    {
        match &hc_exit.site {
            perchcore_family_contracts::ExitSite::Own(site) => {
                insert_low_rank_site(site, &mut replicated_extra_names);
            }
            perchcore_family_contracts::ExitSite::Static { read } => {
                replicated_extra_names.insert(read.name.as_str());
            }
            perchcore_family_contracts::ExitSite::PreviousSite
            | perchcore_family_contracts::ExitSite::Mean => {}
        }
    }

    let mut tensor_nbytes: HashMap<&str, u64> = HashMap::with_capacity(package.target.tensors.len());
    let mut routed_bytes: u128 = 0;
    let mut non_routed_bytes: u128 = 0;
    let mut non_routed_elems: u128 = 0;
    let mut extra_replicated_bytes: u64 = 0;
    for t in &package.target.tensors {
        if t.nbytes == 0 {
            continue;
        }
        tensor_nbytes.insert(t.name.as_str(), t.nbytes);
        if streamed_table_names.contains(t.name.as_str()) {
            continue;
        }
        let elems: u128 = t
            .shape
            .iter()
            .copied()
            .fold(1u128, |acc, d| acc.saturating_mul(u128::from(d)));
        if elems == 0 {
            continue;
        }
        if routed_names.contains(t.name.as_str()) {
            routed_bytes = routed_bytes.saturating_add(u128::from(t.nbytes));
        } else if replicated_extra_names.contains(t.name.as_str()) {
            extra_replicated_bytes = extra_replicated_bytes.saturating_add(t.nbytes);
        } else {
            non_routed_bytes = non_routed_bytes.saturating_add(u128::from(t.nbytes));
            non_routed_elems = non_routed_elems.saturating_add(elems);
        }
    }

    let global_bpe = weight_bytes_per_elem_from_package(package).unwrap_or(2.0);
    let non_routed_bpe = if (!routed_names.is_empty()
        || !streamed_table_names.is_empty()
        || !replicated_extra_names.is_empty())
        && non_routed_bytes > 0
        && non_routed_elems > 0
    {
        let r = (non_routed_bytes as f64) / (non_routed_elems as f64);
        if r.is_finite() && r > 0.0 {
            r
        } else {
            global_bpe
        }
    } else {
        global_bpe
    };

    let mut geom = model_geometry_from_definition(definition, non_routed_bpe);
    geom.extra_replicated_weight_bytes = extra_replicated_bytes;
    apply_exact_recurrent_weight_bytes(definition, &mut geom, |name| {
        tensor_nbytes.get(name).copied()
    });

    let mut rank0_aux: u64 = 0;
    if let Some(draft) = &package.draft {
        for t in &draft.tensors {
            rank0_aux = rank0_aux.saturating_add(t.nbytes);
        }
    }
    if let Some(proj) = &package.projector {
        for t in &proj.tensors {
            rank0_aux = rank0_aux.saturating_add(t.nbytes);
        }
    }
    geom.rank0_auxiliary_weight_bytes = rank0_aux;
    geom.rank0_full_lm_head = !geom.tied_embeddings
        && (definition.head.is_some()
            || definition.draft.as_ref().is_some_and(|d| d.output.is_none()));

    let routed_layers = geom.moe_routed_weight_layers();
    if let Some(moe) = geom.moe.as_mut() {
        let total_slots = routed_layers.saturating_mul(moe.routed_experts);
        if routed_bytes > 0 && total_slots > 0 {
            moe.expert_bytes = ((routed_bytes / u128::from(total_slots)) as u64).max(1);
        }
    }
    geom
}

/// Derive a cost-model [`perchcore_cost_model::ModelGeometry`] from an already
/// planned [`perchcore_executor::ModelLoadPlan`] (used during assessment),
/// separating non-routed decoder BPE, exact routed expert byte size, extra
/// replicated MoE weights, rank-0 auxiliary weights (drafter/vision), and
/// streamed bank floor bytes.
pub fn model_geometry_from_load(
    definition: &perchcore_family_contracts::ModelDefinition,
    load: &perchcore_executor::ModelLoadPlan,
) -> perchcore_cost_model::ModelGeometry {
    use perchcore_family_contracts::{WeightKind, WeightScope};
    use std::collections::{HashMap, HashSet};

    let mut seen_target: HashSet<&str> = HashSet::new();
    let mut target_weight_bytes: HashMap<&str, u64> = HashMap::new();
    let mut routed_bytes: u128 = 0;
    let mut non_routed_bytes: u128 = 0;
    let mut non_routed_elems: u128 = 0;
    let mut total_target_bytes: u128 = 0;
    let mut total_target_elems: u128 = 0;
    let mut extra_replicated_bytes: u64 = 0;
    let mut rank0_aux_bytes: u64 = 0;

    for w in load.weights() {
        let scale_bytes = w.scale.as_ref().map_or(0, |s| s.resident_bytes);
        let stored_bytes = w
            .stored_extent_bytes()
            .ok()
            .or_else(|| w.storage_bytes().ok())
            .unwrap_or(w.resident_bytes)
            .saturating_add(scale_bytes);
        let resident_bytes = w.resident_bytes.saturating_add(scale_bytes);
        let elems: u128 = w
            .descriptor
            .shape
            .iter()
            .copied()
            .fold(1u128, |acc, d| acc.saturating_mul(u128::from(d)));
        let is_target = matches!(
            w.role.scope,
            WeightScope::Target | WeightScope::TargetSublayer(_) | WeightScope::TargetBranch { .. }
        );
        if !is_target {
            // Keep `model_geometry_from_load` invariant between banked
            // (`assessment.rs`) and unbanked (`planning.rs`) load plans when a
            // head/draft routed layer is held `Holding::Banked`.
            let aux_bytes = if matches!(w.holding, perchcore_executor::Holding::Banked { .. }) {
                stored_bytes
            } else {
                resident_bytes
            };
            rank0_aux_bytes = rank0_aux_bytes.saturating_add(aux_bytes);
            continue;
        }
        if !seen_target.insert(w.descriptor.name.as_str()) {
            continue;
        }
        let effective_bytes = if matches!(
            w.role.kind,
            WeightKind::ExpertGate | WeightKind::ExpertUp | WeightKind::ExpertDown
        ) {
            stored_bytes
        } else {
            resident_bytes
        };
        if effective_bytes > 0 {
            target_weight_bytes.insert(w.descriptor.name.as_str(), effective_bytes);
        }
        if effective_bytes > 0 && elems > 0 {
            total_target_bytes = total_target_bytes.saturating_add(u128::from(effective_bytes));
            total_target_elems = total_target_elems.saturating_add(elems);
        }
        match w.role.kind {
            WeightKind::ExpertGate | WeightKind::ExpertUp | WeightKind::ExpertDown => {
                routed_bytes = routed_bytes.saturating_add(u128::from(stored_bytes));
            }
            WeightKind::Router
            | WeightKind::RouterSelectionBias
            | WeightKind::RouterMediaSelectionBias
            | WeightKind::ExpertOutputNorm
            | WeightKind::ExpertScale
            | WeightKind::LatentDown
            | WeightKind::LatentNorm
            | WeightKind::LatentUp
            | WeightKind::ShortcutInputNorm => {
                extra_replicated_bytes = extra_replicated_bytes.saturating_add(resident_bytes);
            }
            kind if is_hyper_connection_weight(kind) => {
                extra_replicated_bytes = extra_replicated_bytes.saturating_add(resident_bytes);
            }
            _ => {
                if resident_bytes > 0 && elems > 0 {
                    non_routed_bytes = non_routed_bytes.saturating_add(u128::from(resident_bytes));
                    non_routed_elems = non_routed_elems.saturating_add(elems);
                }
            }
        }
    }

    let global_bpe = if total_target_bytes > 0 && total_target_elems > 0 {
        let r = (total_target_bytes as f64) / (total_target_elems as f64);
        if r.is_finite() && r > 0.05 && r <= 4.0 {
            r
        } else {
            0.5625
        }
    } else {
        0.5625
    };
    let non_routed_bpe = if (routed_bytes > 0 || extra_replicated_bytes > 0)
        && non_routed_bytes > 0
        && non_routed_elems > 0
    {
        let r = (non_routed_bytes as f64) / (non_routed_elems as f64);
        if r.is_finite() && r > 0.05 && r <= 4.0 {
            r
        } else {
            global_bpe
        }
    } else {
        global_bpe
    };

    let mut geom = model_geometry_from_definition(definition, non_routed_bpe);
    geom.extra_replicated_weight_bytes = extra_replicated_bytes;
    geom.rank0_auxiliary_weight_bytes = rank0_aux_bytes;
    geom.rank0_full_lm_head = !geom.tied_embeddings
        && load
            .head()
            .is_some_and(|head| !head.iter().any(|w| w.role.kind == WeightKind::Output));
    apply_exact_recurrent_weight_bytes(definition, &mut geom, |name| {
        target_weight_bytes.get(name).copied()
    });
    let routed_layers = geom.moe_routed_weight_layers();
    if let Some(moe) = geom.moe.as_mut() {
        let total_slots = routed_layers.saturating_mul(moe.routed_experts);
        if routed_bytes > 0 && total_slots > 0 {
            moe.expert_bytes = ((routed_bytes / u128::from(total_slots)) as u64).max(1);
        }
        if let Some(bank) = load.expert_bank() {
            if let Ok(floor) = bank.floor_storage_demand() {
                moe.min_streamed_bank_bytes = floor.device;
            }
        }
    }
    geom
}

/// Derive a [`perchcore_cost_model::DeviceCapability`] for `dev` from optional
/// measured [`ExecutorCosts`] or proportional discovered hardware properties.
pub fn device_capability_for_device(
    dev: &SelectedDevice,
    vram_available_bytes: u64,
    measured_costs: Option<&perchcore_executor::assessment::ExecutorCosts>,
) -> perchcore_cost_model::DeviceCapability {
    if let Some(costs) = measured_costs {
        let bw = costs.first.activation.bytes_per_second.value;
        let flops = costs.matrix_flops(seismic::Element::bf16());
        let launch = costs.step_round_trip_seconds.value.max(costs.launch());
        if bw.is_finite() && bw > 0.0 && flops.is_finite() && flops > 0.0 {
            return perchcore_cost_model::DeviceCapability::measured(
                bw,
                flops,
                vram_available_bytes,
                if launch.is_finite() && launch > 0.0 {
                    launch
                } else {
                    10e-6
                },
            );
        }
    }

    // Fallback before the measurement job stores `ExecutorCosts`: derive
    // proportional device rates from the executor's discovered hardware unit
    // count (`DeviceProperties::units`: SMs on CUDA, GPU cores on Metal,
    // CUs on Vulkan, worker cores on CPU) and backend/kind, explicitly tagged
    // `RateSource::Estimated`.
    let units = if dev.info.backend() == seismic::BackendName::Cpu {
        std::thread::available_parallelism()
            .map(|n| n.get() as f64)
            .unwrap_or(1.0)
    } else {
        let props = dev
            .info
            .properties()
            .map(|p| seismic::device::UniversalGpuProperties::of(&p))
            .unwrap_or_else(|| seismic::device::UniversalGpuProperties::floor(dev.info.backend()));
        props.units.max(1) as f64
    };
    let (bw_per_unit, flops_per_unit) = estimated_unit_rates(dev.info.backend(), dev.info.kind());
    let launch_overhead_seconds = match dev.info.backend() {
        seismic::BackendName::Cuda => match dev.info.kind() {
            seismic::ExecutorKind::DiscreteGpu => 10e-6,
            _ => 12e-6,
        },
        seismic::BackendName::Metal => 15e-6,
        seismic::BackendName::Vulkan => 20e-6,
        seismic::BackendName::Cpu => 25e-6,
    };
    perchcore_cost_model::DeviceCapability::estimated(
        units * bw_per_unit,
        units * flops_per_unit,
        vram_available_bytes,
        launch_overhead_seconds,
    )
}

/// Derive a [`perchcore_cost_model::DeviceCapability`] for `dev` from its
/// stored [`ExecutorCosts`] measurements when available
/// ([`perchcore_cost_model::RateSource::Measured`]), or proportionally from its
/// discovered hardware properties (`units`, backend, kind) when no measurement
/// record has been stored yet ([`perchcore_cost_model::RateSource::Estimated`]).
pub fn device_capability_for(
    manifest: &ExecutionManifest,
    dev: &SelectedDevice,
    vram_available_bytes: u64,
) -> perchcore_cost_model::DeviceCapability {
    let measured = manifest.kernel_cache.as_deref().and_then(|kernels| {
        match crate::assessment::stored_measurements(
            &dev.reading.topology,
            &dev.info,
            kernels,
            manifest.store(),
        ) {
            Measurements::Measured { costs, .. } => Some(costs),
            _ => None,
        }
    });
    device_capability_for_device(dev, vram_available_bytes, measured.as_deref())
}

/// Derive the requested total KV/state VRAM budget in bytes AND the single-owner
/// admitted history row count from `manifest.definition`,
/// `manifest.model.kv_codec`, and `manifest.service` using
/// [`perchcore_executor::StateResourcePlan`].
pub fn requested_kv_plan(
    manifest: &ExecutionManifest,
    selected: &SelectedDevice,
) -> Result<(u64, usize), ExecutionPlanningError> {
    let resident = plan_resident(manifest, selected)?;
    let budget = MemoryBudget::of_selected_stable(selected).map_err(ExecutionPlanningError::Plan)?;
    let policy = resident.policy();
    let capacity = perchcore_executor::ResourceCapacity {
        domain_bytes: budget.capacity().max(1 << 30),
        tensor_operations: perchcore_executor::TensorOperations::of(
            resident.device().tensor_operations(),
        ),
        allocations: resident.device().allocations(),
    };
    let state_plan = perchcore_executor::ResourcePlanner::state_plan(
        &manifest.definition,
        resident.load(),
        policy.method(),
        policy.codec(),
        policy.limits(),
        capacity,
    )
    .map_err(|e| ExecutionPlanningError::Plan(PlanError::ResourcePlanning(e)))?;
    let state = state_plan.target_state();
    let workload_bytes = state_plan.capacity().workload_state_bytes;
    let startup_bytes = state_plan
        .startup_state_bytes()
        .map_err(|e| ExecutionPlanningError::Plan(PlanError::ResourcePlanning(e)))?;
    let kv_rows = state
        .domains
        .iter()
        .filter(|d| matches!(d.kind, perchcore_state::HistoryDomainKind::Token))
        .map(|d| d.rows)
        .min()
        .or_else(|| state.domains.iter().map(|d| d.rows).max())
        .unwrap_or(manifest.definition.decoder.context_limit as usize);
    let admitted_rows = crate::execution::admitted_mesh_history_rows(
        manifest.definition.decoder.context_limit,
        Some(kv_rows),
    );
    Ok((workload_bytes.max(startup_bytes), admitted_rows))
}

/// Derive the requested total KV/state VRAM budget in bytes from
/// `manifest.definition`, `manifest.model.kv_codec`, and `manifest.service`
/// using the single-owner [`perchcore_executor::StateResourcePlan`] layout.
pub fn requested_kv_budget_bytes(
    manifest: &ExecutionManifest,
    selected: &SelectedDevice,
) -> Result<u64, ExecutionPlanningError> {
    requested_kv_plan(manifest, selected).map(|(bytes, _)| bytes)
}

/// Estimate whether resident `ExpertOwned` EP across `per_rank_budgets` can fit
/// each rank's sliced weight footprint within its effective per-rank weight
/// budget (`min(budget.available(), weight_bound)`).
///
/// Used when an unsliced singleton `plan_banked` probe streams under
/// `weight_bound` on a multi-device mesh (`P >= 2`), so resident `ExpertOwned`
/// EP is not excluded solely because the full unsliced model exceeds one rank.
fn resident_ep_fits_per_rank(
    model: &perchcore_cost_model::ModelGeometry,
    load: &perchcore_executor::ModelLoadPlan,
    weight_bound: Option<perchcore_executor::WeightBound>,
    per_rank_budgets: &[MemoryBudget],
) -> bool {
    use perchcore_family_contracts::WeightKind;

    let Some(moe) = model.moe.as_ref() else {
        return false;
    };
    let p = per_rank_budgets.len() as u64;
    if p < 2 || moe.routed_experts < p {
        return false;
    }

    let Ok(total_bytes) = load.weight_bytes() else {
        return false;
    };
    let mut routed_bytes = 0u64;
    let mut shared_bytes = 0u64;
    let mut tp_sharded_bytes = 0u64;
    let mut seen = std::collections::HashSet::new();
    for weight in load.weights() {
        // Deduplicate by physical storage identity so looped-core visits and
        // tied weights are counted strictly once, matching `load.weight_bytes()`.
        if !seen.insert(weight.storage_identity()) {
            continue;
        }
        let Ok(bytes) = weight.storage_bytes() else {
            return false;
        };
        match weight.role.kind {
            WeightKind::ExpertGate | WeightKind::ExpertUp | WeightKind::ExpertDown => {
                routed_bytes = routed_bytes.saturating_add(bytes);
            }
            WeightKind::SharedGate | WeightKind::SharedUp | WeightKind::SharedDown => {
                shared_bytes = shared_bytes.saturating_add(bytes);
            }
            WeightKind::Query
            | WeightKind::Key
            | WeightKind::Value
            | WeightKind::AttentionOutput
            | WeightKind::DenseGate
            | WeightKind::DenseUp
            | WeightKind::DenseDown => {
                tp_sharded_bytes = tp_sharded_bytes.saturating_add(bytes);
            }
            WeightKind::Output if !model.tied_embeddings => {
                tp_sharded_bytes = tp_sharded_bytes.saturating_add(bytes);
            }
            _ => {}
        }
    }
    if routed_bytes == 0 {
        return false;
    }
    let replicated_bytes = total_bytes
        .saturating_sub(routed_bytes)
        .saturating_sub(shared_bytes)
        .saturating_sub(tp_sharded_bytes);
    let base_per_rank = replicated_bytes.saturating_add(tp_sharded_bytes.div_ceil(p));
    let expert_step = routed_bytes.div_ceil(moe.routed_experts).max(1);

    let rank_limits: Vec<u64> = per_rank_budgets
        .iter()
        .map(|budget| {
            weight_bound.map_or(budget.available(), |bound| {
                bound.bytes().min(budget.available())
            })
        })
        .collect();

    let owner_candidates: Vec<Option<usize>> = if shared_bytes > 0 {
        (0..per_rank_budgets.len()).map(Some).collect()
    } else {
        vec![None]
    };
    owner_candidates.into_iter().any(|shared_owner| {
        let mut total_fit_experts = 0u64;
        for (rank, &limit) in rank_limits.iter().enumerate() {
            let base = if shared_owner == Some(rank) {
                base_per_rank.saturating_add(shared_bytes)
            } else {
                base_per_rank
            };
            let Some(spare) = limit.checked_sub(base) else {
                return false;
            };
            let fit_experts = spare / expert_step;
            if fit_experts == 0 {
                return false;
            }
            total_fit_experts = total_fit_experts.saturating_add(fit_experts);
        }
        total_fit_experts >= moe.routed_experts
    })
}

/// Single-owner parameters for constructing a [`perchcore_cost_model::PlacementInput`]
/// identically across static catalog assessment (`assessment.rs`), live load
/// preview (`preview.rs`), and live mesh execution planning (`planning.rs`).
pub(crate) struct PlacementInputParams<'a> {
    pub selected: &'a [SelectedDevice],
    pub budget: &'a perchcore_executor::MeshBudget,
    /// Per-rank runtime/workspace/graph overhead bytes deducted from each rank's
    /// `vram_available_bytes` before `solve_placement`.
    pub per_rank_overhead: &'a [u64],
    /// Optional per-rank banked runtime/workspace/graph overhead bytes for
    /// bank-streamed MoE candidates. When `Some`, each rank's
    /// [`perchcore_cost_model::DeviceCapability::streamed_vram_available_bytes`]
    /// is populated as `store.available.saturating_sub(banked_overhead[r])`,
    /// preserving exact per-rank budgets both when `banked_overhead > resident_overhead`
    /// and when `banked_overhead < resident_overhead`.
    pub per_rank_banked_overhead: Option<&'a [u64]>,
    /// Per-rank measured [`ExecutorCosts`] (peer `same_device_model` fallback is
    /// applied uniformly when an entry is `None`).
    pub per_rank_costs: &'a [Option<&'a perchcore_executor::assessment::ExecutorCosts>],
    pub group_links: std::collections::BTreeMap<Vec<usize>, perchcore_cost_model::LinkCurve>,
    pub model: perchcore_cost_model::ModelGeometry,
    pub target_kv_budget_bytes: u64,
    pub prefill_tokens: u64,
    /// Optional mandatory streamed bank floor charge applied to
    /// `model.moe.min_streamed_bank_bytes`.
    pub min_streamed_bank_bytes: Option<u64>,
}

/// Build the authoritative [`perchcore_cost_model::PlacementInput`] shared by
/// both static assessment (`assessment.rs`) and live execution planning
/// (`planning.rs` / `preview.rs`):
/// - deducts `per_rank_overhead[r]` from every candidate device's available VRAM
///   before `solve_placement` so optional spare-VRAM consumers never consume
///   mandatory per-rank runtime/workspace/graph overhead;
/// - attaches per-rank `elastic_bank_reserve_bytes` from `MeshBudget::rank_elastic_bank_reserve_bytes`
///   so streamed MoE slot sizing respects WDDM / TTM / UMA elastic reserves;
/// - resolves per-rank measured `ExecutorCosts` with homogeneous peer fallback;
/// - propagates any explicit `min_streamed_bank_bytes` floor onto `model.moe`.
pub(crate) fn build_placement_input(
    mut params: PlacementInputParams<'_>,
) -> perchcore_cost_model::PlacementInput {
    let devices: Vec<perchcore_cost_model::DeviceCapability> = params
        .selected
        .iter()
        .zip(&params.budget.devices)
        .enumerate()
        .map(|(idx, (dev, store))| {
            let costs = params
                .per_rank_costs
                .get(idx)
                .copied()
                .flatten()
                .or_else(|| {
                    params
                        .selected
                        .iter()
                        .zip(params.per_rank_costs)
                        .find_map(|(peer, peer_costs)| {
                            peer_costs
                                .filter(|_| same_device_model(&dev.info, &peer.info))
                        })
                });
            let overhead = params.per_rank_overhead.get(idx).copied().unwrap_or(0);
            let avail = store.available.saturating_sub(overhead);
            let elastic_reserve = params.budget.rank_elastic_bank_reserve_bytes(idx);
            let mut cap = device_capability_for_device(dev, avail, costs)
                .with_elastic_bank_reserve(elastic_reserve);
            if let Some(banked_overheads) = params.per_rank_banked_overhead {
                let banked_oh = banked_overheads.get(idx).copied().unwrap_or(overhead);
                cap = cap.with_streamed_vram_available(store.available.saturating_sub(banked_oh));
            }
            cap
        })
        .collect();
    if let (Some(moe), Some(floor_bytes)) = (
        params.model.moe.as_mut(),
        params.min_streamed_bank_bytes,
    ) {
        moe.min_streamed_bank_bytes = floor_bytes;
    }
    perchcore_cost_model::PlacementInput {
        devices,
        group_links: params.group_links,
        model: params.model,
        target_kv_budget_bytes: params.target_kv_budget_bytes,
        workload: perchcore_cost_model::WorkloadPrior::interactive(params.prefill_tokens),
    }
}

fn device_overhead_from_structure(
    definition: &perchcore_family_contracts::ModelDefinition,
    resident: &perchcore_executor::ExecutionPlanDraft,
    structure: &perchcore_executor::assessment::StructuralCharge,
    dev: &SelectedDevice,
) -> u64 {
    structure
        .charge_at_context_with_pricing(
            definition,
            definition.decoder.context_limit,
            resident,
            dev.graph_cost,
        )
        .ok()
        .and_then(|charge| {
            charge
                .device_overhead_bytes(&dev.reading.topology, &dev.info)
                .ok()
        })
        .unwrap_or(0)
}

fn device_overhead_for_resident(
    definition: &perchcore_family_contracts::ModelDefinition,
    resident: &perchcore_executor::ExecutionPlanDraft,
    dev: &SelectedDevice,
) -> u64 {
    perchcore_executor::assessment::StructuralCharge::of(definition, resident)
        .ok()
        .map_or(0, |structure| {
            device_overhead_from_structure(definition, resident, &structure, dev)
        })
}

/// Derive the single-owner streamed `ExpertBank` floor VRAM charge and banked
/// device runtime/workspace/graph overhead from [`ExecutionPlanDraft::floor_forms`]
/// (matching `assessment.rs` without running a slow unsliced `plan_banked`
/// search or failing on single-GPU VRAM shortage).
fn streamed_bank_floor_and_overhead(
    definition: &perchcore_family_contracts::ModelDefinition,
    resident: &perchcore_executor::ExecutionPlanDraft,
    dev: &SelectedDevice,
) -> Option<(u64, u64)> {
    let forms = resident
        .floor_forms(definition, None, |draft| {
            let structure =
                perchcore_executor::assessment::StructuralCharge::of(definition, draft)?;
            Ok::<_, perchcore_executor::assessment::AssessmentError>((structure, ()))
        })
        .ok()?;
    let bank_form = forms.bank()?;
    bank_form.minimum_floor_and_overhead(
        definition,
        definition.decoder.context_limit,
        &dev.reading.topology,
        &dev.info,
        dev.graph_cost,
    )
}

fn head_workload_state_bytes_for_resident(
    manifest: &ExecutionManifest,
    resident: &perchcore_executor::ExecutionPlanDraft,
    selected: &SelectedDevice,
) -> u64 {
    if resident.load().head().is_none() {
        return 0;
    }
    let Ok(budget) = MemoryBudget::of_selected_stable(selected) else {
        return 0;
    };
    let policy = resident.policy();
    let capacity = perchcore_executor::ResourceCapacity {
        domain_bytes: budget.capacity().max(1 << 30),
        tensor_operations: perchcore_executor::TensorOperations::of(
            resident.device().tensor_operations(),
        ),
        allocations: resident.device().allocations(),
    };
    perchcore_executor::ResourcePlanner::state_plan(
        &manifest.definition,
        resident.load(),
        policy.method(),
        policy.codec(),
        policy.limits(),
        capacity,
    )
    .ok()
    .and_then(|state| state.head_workload_state_bytes().ok())
    .unwrap_or(0)
}

/// Plan unified `P >= 1` execution through `PlacementSolver` → `MeshShardPlan`
/// → `MeshBudget` → rank-0 [`plan_execution`].
///
/// Uses live device headroom (`MemoryBudget::of_selected_live`), deducts
/// per-rank runtime/workspace/graph overhead identically to static assessment
/// via [`build_placement_input`], and attaches per-rank `elastic_bank_reserve_bytes`.
///
/// When `selected.len() == 1`, `PlacementPlan::is_single_device()` is `true`
/// and this delegates directly to [`plan_execution`] with zero multi-device
/// overhead.
pub fn plan_mesh_execution<C: HeldCharge>(
    manifest: &ExecutionManifest,
    selected: Vec<SelectedDevice>,
    mut group_links: std::collections::BTreeMap<Vec<usize>, perchcore_cost_model::LinkCurve>,
    target_kv_budget_bytes: u64,
) -> Result<MeshExecutionPlan<C>, ExecutionPlanningError> {
    if selected.is_empty() {
        return Err(ExecutionPlanningError::Plan(PlanError::ResourcePlanning(
            "mesh execution requires at least one selected device".into(),
        )));
    }
    // Single-owner eligibility gate: models with unsupported decoder output forms
    // (`PostNorm`, `ScaledPostNorm`, `GatedPostNorm`) cannot run on
    // `ShardedMeshExecutor`, so force single-device placement by construction.
    if sharded_mesh_unsupported_output_form(&manifest.definition).is_some() {
        group_links.clear();
    }
    let per_rank_budgets: Vec<MemoryBudget> = selected
        .iter()
        .map(MemoryBudget::of_selected_live)
        .collect::<Result<_, _>>()
        .map_err(ExecutionPlanningError::Plan)?;
    let initial_budget = perchcore_executor::MeshBudget::from_budgets(per_rank_budgets.clone())
        .map_err(ExecutionPlanningError::Plan)?;

    let primary_resident = plan_resident(manifest, &selected[0]).ok();
    let mut model = match primary_resident.as_ref() {
        Some(resident) => model_geometry_from_load(&manifest.definition, resident.load()),
        None => model_geometry_from_manifest(&manifest.definition, &manifest.package),
    };
    let primary_structure = primary_resident.as_ref().and_then(|resident| {
        perchcore_executor::assessment::StructuralCharge::of(&manifest.definition, resident).ok()
    });
    let (drafter_admitted, _) = crate::execution::admitted_sharded_drafter_method(manifest);
    if selected.len() >= 2 && !drafter_admitted {
        model.rank0_full_lm_head = false;
    }
    let head_kv_bytes = if drafter_admitted {
        primary_structure
            .as_ref()
            .and_then(|structure| {
                structure
                    .head_state_bytes_at_context(manifest.definition.decoder.context_limit)
                    .ok()
            })
            .unwrap_or_else(|| {
                primary_resident.as_ref().map_or(0, |resident| {
                    head_workload_state_bytes_for_resident(manifest, resident, &selected[0])
                })
            })
            .min(target_kv_budget_bytes)
    } else {
        0
    };
    let shardable_kv_budget_bytes = target_kv_budget_bytes.saturating_sub(head_kv_bytes);
    model.rank0_unsharded_kv_bytes = head_kv_bytes;

    let primary_overhead = match (primary_resident.as_ref(), primary_structure.as_ref()) {
        (Some(resident), Some(structure)) => {
            device_overhead_from_structure(&manifest.definition, resident, structure, &selected[0])
        }
        _ => 0,
    };
    let per_rank_overhead: Vec<u64> = selected
        .iter()
        .enumerate()
        .map(|(idx, dev)| {
            if idx == 0
                || (same_device_model(&dev.info, &selected[0].info)
                    && dev.graph_cost == selected[0].graph_cost)
            {
                primary_overhead
            } else {
                plan_resident(manifest, dev).ok().map_or(primary_overhead, |res| {
                    device_overhead_for_resident(&manifest.definition, &res, dev)
                })
            }
        })
        .collect();
    // Authoritative residency attestation:
    // - `PlanForm::Whole` forbids streaming (`allow_streamed_experts = false`).
    // - `PlanForm::Streamed` forces streaming (`streamed_experts = true`),
    //   propagating `PlanError::Pending` from stored measurements.
    // - `PlanForm::None` on streaming-capable devices enables streamed MoE
    //   admission (`allow_streamed_experts = true`) alongside resident
    //   `ExpertOwned` competition so multi-GPU planning is monotone with `P = 1`
    //   whenever routed experts exceed aggregate VRAM (while still preferring
    //   resident `ExpertOwned` whenever it fits and wins on price).
    // - When `weight_bound` is set without `PlanForm::Streamed`, exclude
    //   resident-only `ExpertOwned` only if unsliced weights exceed `weight_bound`
    //   AND per-rank sliced resident EP also fails to fit within per-rank weight
    //   budgets.
    // - Always derive exact `min_streamed_bank_bytes` and banked overhead from
    //   single-owner `ExecutionPlanDraft::floor_forms` (matching `assessment.rs`)
    //   so `solve_attention` and the feasibility gate see the true 63-layer
    //   streamed floor without running slow unsliced `plan_banked` probes.
    let forced_whole = matches!(manifest.plan_form, Some(PlanForm::Whole));
    let forced_streamed = matches!(manifest.plan_form, Some(PlanForm::Streamed));
    let mut min_streamed_bank_bytes: Option<u64> = None;
    let mut per_rank_banked_overhead = per_rank_overhead.clone();
    let mut has_banked_overhead = false;
    if model.moe.is_some() {
        let supports_streaming = !forced_whole
            && selected.iter().all(|dev| {
                perchcore_executor::device_supports_streamed_experts(dev, &manifest.definition)
            });
        let mut streamed_experts = forced_streamed;
        if forced_streamed || manifest.model.weight_bound.is_some() {
            if let Some(kernels) = manifest.kernel_cache.as_deref() {
                for dev in &selected {
                    if let Measurements::Pending(pending) = crate::assessment::stored_measurements(
                        &dev.reading.topology,
                        &dev.info,
                        kernels,
                        manifest.store(),
                    ) {
                        return Err(ExecutionPlanningError::Plan(PlanError::Pending(pending)));
                    }
                }
            }
            if !forced_streamed {
                if let (Some(bound), Some(resident)) =
                    (manifest.model.weight_bound, primary_resident.as_ref())
                {
                    let unsliced_exceeds_bound = resident
                        .load()
                        .weight_bytes()
                        .is_ok_and(|bytes| bytes > bound.bytes());
                    if unsliced_exceeds_bound
                        && !resident_ep_fits_per_rank(
                            &model,
                            resident.load(),
                            Some(bound),
                            &per_rank_budgets,
                        )
                    {
                        streamed_experts = true;
                    }
                }
            }
        }
        if selected.len() >= 2 && (supports_streaming || forced_streamed) {
            let primary_banked = primary_resident.as_ref().and_then(|resident| {
                streamed_bank_floor_and_overhead(&manifest.definition, resident, &selected[0])
            });
            if let Some((primary_floor, primary_banked_oh)) = primary_banked {
                has_banked_overhead = true;
                min_streamed_bank_bytes = Some(primary_floor);
                for (idx, dev) in selected.iter().enumerate() {
                    let (floor_b, banked_oh) = if idx == 0
                        || (same_device_model(&dev.info, &selected[0].info)
                            && dev.graph_cost == selected[0].graph_cost)
                    {
                        (primary_floor, primary_banked_oh)
                    } else {
                        plan_resident(manifest, dev)
                            .ok()
                            .and_then(|res| {
                                streamed_bank_floor_and_overhead(&manifest.definition, &res, dev)
                            })
                            .unwrap_or((primary_floor, primary_banked_oh))
                    };
                    min_streamed_bank_bytes = Some(
                        min_streamed_bank_bytes.map_or(floor_b, |prev| prev.max(floor_b)),
                    );
                    // Preserve the exact tightest windowed banked overhead per rank
                    // (matching `assessment.rs::assess_mesh_pooled_fit`) without
                    // clamping up to `per_rank_overhead[idx]` when `banked_oh < resident_oh`.
                    per_rank_banked_overhead[idx] = banked_oh;
                }
            }
        }
        let measured_transfer_bw = manifest.kernel_cache.as_deref().and_then(|kernels| {
            let records = perchcore_executor::KernelCache::measurement_records(kernels);
            let (streamed, _) = perchcore_executor::assessment::StreamedFigures::stored(
                &selected[0].reading.topology,
                &selected[0].info,
                manifest.store(),
                &records,
            );
            match streamed {
                Priced::Measured(figures) => {
                    let spb = figures
                        .transfer
                        .map(|line| line.seconds_per_byte())
                        .filter(|&s| s.is_finite() && s > 0.0)
                        .or_else(|| figures.memory.filter(|&s| s.is_finite() && s > 0.0))
                        .or_else(|| {
                            let s = figures.read.seconds_per_byte();
                            (s.is_finite() && s > 0.0).then_some(s)
                        })?;
                    Some(1.0 / spb)
                }
                _ => None,
            }
        });
        if let Some(moe) = model.moe.as_mut() {
            if streamed_experts {
                moe.streamed_experts = true;
            }
            if supports_streaming {
                moe.allow_streamed_experts = true;
            }
            if let Some(bw) = measured_transfer_bw {
                moe.streamed_transfer_bytes_per_sec = bw;
            }
        }
    }
    let placement_overhead = if model
        .moe
        .as_ref()
        .is_some_and(perchcore_cost_model::MoeGeometry::is_bank_streamed)
    {
        &per_rank_banked_overhead
    } else {
        &per_rank_overhead
    };
    let placement_banked_overhead = has_banked_overhead.then_some(per_rank_banked_overhead.as_slice());
    let per_device_costs: Vec<Option<std::sync::Arc<perchcore_executor::assessment::ExecutorCosts>>> =
        selected
            .iter()
            .map(|dev| {
                manifest.kernel_cache.as_deref().and_then(|kernels| {
                    match crate::assessment::stored_measurements(
                        &dev.reading.topology,
                        &dev.info,
                        kernels,
                        manifest.store(),
                    ) {
                        Measurements::Measured { costs, .. } => Some(costs),
                        _ => None,
                    }
                })
            })
            .collect();
    let per_rank_cost_refs: Vec<Option<&perchcore_executor::assessment::ExecutorCosts>> =
        per_device_costs.iter().map(|c| c.as_deref()).collect();
    let input = build_placement_input(PlacementInputParams {
        selected: &selected,
        budget: &initial_budget,
        per_rank_overhead: placement_overhead,
        per_rank_banked_overhead: placement_banked_overhead,
        per_rank_costs: &per_rank_cost_refs,
        group_links,
        model,
        target_kv_budget_bytes: shardable_kv_budget_bytes,
        prefill_tokens: manifest.service.prefill_tokens() as u64,
        min_streamed_bank_bytes,
    });
    let single_device_placement_for =
        |idx: usize,
         draft: &ChargedDraft<C>,
         base_input: &perchcore_cost_model::PlacementInput|
         -> Result<perchcore_cost_model::PlacementPlan, ExecutionPlanningError> {
            let mut fallback_input = base_input.clone();
            fallback_input.group_links.clear();
            if draft.draft().load().expert_bank().is_some() {
                if let Some(moe) = fallback_input.model.moe.as_mut() {
                    moe.streamed_experts = true;
                }
            }
            let needed = single_device_fallback_vram_needed(
                &fallback_input.model,
                target_kv_budget_bytes,
            );
            for (i, cap) in fallback_input.devices.iter_mut().enumerate() {
                cap.vram_available_bytes = if i == idx {
                    cap.vram_available_bytes.max(needed)
                } else {
                    0
                };
                cap.streamed_vram_available_bytes = None;
            }
            perchcore_cost_model::solve_placement(&fallback_input).map_err(|e| {
                ExecutionPlanningError::Plan(PlanError::ResourcePlanning(e.to_string()))
            })
        };

    let try_single_device_candidates =
        |skip: Option<usize>| -> Result<Option<(usize, ChargedDraft<C>)>, ExecutionPlanningError> {
            let mut order: Vec<usize> = (0..selected.len())
                .filter(|&idx| Some(idx) != skip)
                .collect();
            order.sort_by(|&a, &b| {
                initial_budget.devices[b]
                    .available
                    .cmp(&initial_budget.devices[a].available)
                    .then_with(|| a.cmp(&b))
            });
            let mut first_err: Option<ExecutionPlanningError> = None;
            for idx in order {
                match plan_execution::<C>(manifest, &selected[idx]) {
                    Ok(draft) => return Ok(Some((idx, draft))),
                    Err(err @ ExecutionPlanningError::Plan(PlanError::Pending(_))) => {
                        return Err(err);
                    }
                    Err(err) => {
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                    }
                }
            }
            match first_err {
                Some(err) => Err(err),
                None => Ok(None),
            }
        };

    let (placement, primary_draft) = match perchcore_cost_model::solve_placement(&input) {
        Ok(placement) if !placement.is_single_device() => (placement, None),
        Ok(placement) => {
            let rank0_idx = placement.rank0_device();
            match plan_execution::<C>(manifest, &selected[rank0_idx]) {
                Ok(draft) => (placement, Some(draft)),
                Err(err @ ExecutionPlanningError::Plan(PlanError::Resource(_)))
                    if selected.len() >= 2 =>
                {
                    // Runtime/graph overhead on `rank0_idx` exceeded its live capacity;
                    // try the remaining candidate GPUs ordered by descending VRAM.
                    match try_single_device_candidates(Some(rank0_idx)) {
                        Ok(Some((idx, draft))) => {
                            let placement = single_device_placement_for(idx, &draft, &input)?;
                            (placement, Some(draft))
                        }
                        Err(pending @ ExecutionPlanningError::Plan(PlanError::Pending(_))) => {
                            return Err(pending);
                        }
                        _ => return Err(err),
                    }
                }
                Err(err) => return Err(err),
            }
        }
        Err(placement_err) => {
            let multi_gpu_error = if selected.len() >= 2 && !input.group_links.is_empty() {
                multi_gpu_infeasible_error(
                    &placement_err,
                    &initial_budget,
                    &per_rank_overhead,
                    &per_rank_banked_overhead,
                )
            } else {
                None
            };
            let try_single = multi_gpu_error.is_none()
                || single_device_could_plausibly_fit(
                    &input,
                    target_kv_budget_bytes,
                    &initial_budget,
                    &per_rank_overhead,
                    &per_rank_banked_overhead,
                    has_banked_overhead,
                );
            if try_single {
                match try_single_device_candidates(None) {
                    Ok(Some((idx, draft))) => {
                        let placement = single_device_placement_for(idx, &draft, &input)?;
                        (placement, Some(draft))
                    }
                    Err(pending @ ExecutionPlanningError::Plan(PlanError::Pending(_))) => {
                        return Err(pending);
                    }
                    Err(single_err) => {
                        return Err(multi_gpu_error.unwrap_or(single_err));
                    }
                    Ok(None) => {
                        return Err(multi_gpu_error.unwrap_or_else(|| {
                            ExecutionPlanningError::Plan(PlanError::ResourcePlanning(
                                placement_err.to_string(),
                            ))
                        }));
                    }
                }
            } else {
                return Err(multi_gpu_error.unwrap_or_else(|| {
                    ExecutionPlanningError::Plan(PlanError::ResourcePlanning(
                        placement_err.to_string(),
                    ))
                }));
            }
        }
    };
    let shards = perchcore_executor::MeshShardPlan::from_definition_for_streamed(
        &manifest.definition,
        &placement,
        placement.streamed_experts,
    )
    .map_err(|e| ExecutionPlanningError::Plan(PlanError::ResourcePlanning(e)))?;
    let ordered_devices: Vec<SelectedDevice> = placement
        .active_devices
        .iter()
        .map(|&idx| selected[idx].clone())
        .collect();
    let ordered_budgets: Vec<MemoryBudget> = placement
        .active_devices
        .iter()
        .map(|&idx| per_rank_budgets[idx].clone())
        .collect();
    let final_overhead = if placement.streamed_experts {
        &per_rank_banked_overhead
    } else {
        &per_rank_overhead
    };
    let ordered_overheads: Vec<u64> = placement
        .active_devices
        .iter()
        .map(|&idx| final_overhead[idx])
        .collect();
    let effective_min_streamed_bank_bytes = if placement.streamed_experts {
        min_streamed_bank_bytes.unwrap_or_else(|| {
            input.model.moe.as_ref().map_or(0, |moe| {
                moe.selected_experts
                    .min(moe.routed_experts)
                    .saturating_mul(moe.expert_bytes)
                    .max(moe.min_streamed_bank_bytes)
            })
        })
    } else {
        0
    };
    let budget = perchcore_executor::MeshBudget::from_budgets(ordered_budgets)
        .map_err(ExecutionPlanningError::Plan)?;
    Ok(MeshExecutionPlan {
        devices: ordered_devices,
        budget,
        placement,
        shards,
        per_rank_overhead_bytes: ordered_overheads,
        min_streamed_bank_bytes: effective_min_streamed_bank_bytes,
        primary_draft,
    })
}

/// Convert a multi-GPU [`perchcore_cost_model::PlacementError::Infeasible`]
/// shortage into a [`PlanError::Resource`] capacity error using pooled active
/// multi-GPU VRAM totals (when aggregate demand exceeds aggregate live VRAM)
/// or the bottleneck rank's physical VRAM totals (when an individual rank
/// overflows despite aggregate slack), never falling back to a misleading
/// single-card requirement on a multi-GPU system (issue #453).
fn multi_gpu_infeasible_error(
    placement_err: &perchcore_cost_model::PlacementError,
    initial_budget: &perchcore_executor::MeshBudget,
    per_rank_overhead: &[u64],
    per_rank_banked_overhead: &[u64],
) -> Option<ExecutionPlanningError> {
    let perchcore_cost_model::PlacementError::Infeasible {
        shortage: Some(shortage),
        ..
    } = placement_err
    else {
        return None;
    };
    if shortage.active_devices.len() < 2 {
        return None;
    }
    let oh_for = |dev_idx: usize| -> u64 {
        if shortage.streamed_experts {
            per_rank_banked_overhead.get(dev_idx).copied().unwrap_or(0)
        } else {
            per_rank_overhead.get(dev_idx).copied().unwrap_or(0)
        }
    };
    let total_oh: u64 = shortage
        .active_devices
        .iter()
        .map(|&dev_idx| oh_for(dev_idx))
        .fold(0u64, u64::saturating_add);
    let pooled_required = shortage.total_required_bytes.saturating_add(total_oh);
    let pooled_available: u64 = shortage
        .active_devices
        .iter()
        .filter_map(|&dev_idx| initial_budget.devices.get(dev_idx).map(|d| d.available))
        .fold(0u64, u64::saturating_add);
    let (required, available) = if pooled_required > pooled_available {
        (pooled_required, pooled_available)
    } else {
        let lim_oh = oh_for(shortage.limiting_device);
        let lim_req = shortage.limiting_rank_required_bytes.saturating_add(lim_oh);
        let lim_avail = initial_budget
            .devices
            .get(shortage.limiting_device)
            .map_or(
                shortage.limiting_rank_available_bytes.saturating_add(lim_oh),
                |d| d.available,
            );
        (lim_req.max(lim_avail.saturating_add(1)), lim_avail)
    };
    Some(ExecutionPlanningError::Plan(PlanError::Resource(
        perchcore_executor::CapacityError::new(
            perchcore_executor::ResourceKind::DeviceMemory,
            required,
            available,
        ),
    )))
}

/// Conservative O(1) lower bound on whether any single candidate GPU could
/// plausibly fit `input` (even after parking `rank0_auxiliary_weight_bytes` in
/// host RAM on a single GPU). Prevents `plan_mesh_execution` from spending
/// minutes running futile single-GPU bank-ladder searches across every card
/// when full-context KV + mandatory non-expert weights already dwarf one GPU's
/// VRAM (issue #453).
fn single_device_could_plausibly_fit(
    input: &perchcore_cost_model::PlacementInput,
    target_kv_budget_bytes: u64,
    initial_budget: &perchcore_executor::MeshBudget,
    per_rank_overhead: &[u64],
    per_rank_banked_overhead: &[u64],
    has_banked_overhead: bool,
) -> bool {
    let max_single_avail = initial_budget
        .devices
        .iter()
        .map(|d| d.available)
        .max()
        .unwrap_or(0);
    let streamable = input
        .model
        .moe
        .as_ref()
        .is_some_and(|m| m.streamed_experts || m.allow_streamed_experts);
    let target_only_weights = if streamable {
        let mut streamed_model = input.model.clone();
        if let Some(moe) = streamed_model.moe.as_mut() {
            moe.streamed_experts = true;
        }
        streamed_model
            .resident_weight_bytes()
            .saturating_sub(streamed_model.rank0_auxiliary_weight_bytes)
    } else {
        input
            .model
            .resident_weight_bytes()
            .saturating_sub(input.model.rank0_auxiliary_weight_bytes)
    };
    let bank_floor = if streamable {
        input.model.moe.as_ref().map_or(0, |moe| {
            moe.selected_experts
                .min(moe.routed_experts)
                .saturating_mul(moe.expert_bytes)
                .max(moe.min_streamed_bank_bytes)
        })
    } else {
        0
    };
    let min_overhead = if streamable && has_banked_overhead {
        per_rank_banked_overhead.iter().copied().min().unwrap_or(0)
    } else {
        per_rank_overhead.iter().copied().min().unwrap_or(0)
    };
    let lower_bound = target_only_weights
        .saturating_add(target_kv_budget_bytes)
        .saturating_add(bank_floor)
        .saturating_add(min_overhead);
    lower_bound <= max_single_avail
}

/// Minimum synthetic VRAM floor needed by `single_device_placement_for` so a
/// single-device `PlacementPlan` built around an already-succeeded
/// `plan_execution` draft can never fail `solve_placement`'s streamed bank
/// floor or overhead gates (issue #453).
fn single_device_fallback_vram_needed(
    model: &perchcore_cost_model::ModelGeometry,
    target_kv_budget_bytes: u64,
) -> u64 {
    let streamed_reserve = model
        .moe
        .as_ref()
        .filter(|m| m.is_bank_streamed())
        .map_or(0, |moe| {
            moe.selected_experts
                .min(moe.routed_experts)
                .saturating_mul(moe.expert_bytes)
                .max(moe.min_streamed_bank_bytes)
                .saturating_add(moe.streamed_overhead_delta_bytes)
        });
    model
        .total_weight_bytes()
        .max(model.resident_weight_bytes())
        .saturating_add(target_kv_budget_bytes)
        .saturating_add(streamed_reserve)
        .saturating_add(16 << 20)
}

