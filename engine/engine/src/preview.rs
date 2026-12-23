//! Read-only load planning (integration spec §4.2, §7.3): which executor a
//! load of a resolved configuration would use and how much it claims at
//! startup, charged along the executor's placement. Opens no
//! device, reads no weight payload and allocates nothing; a load repeats
//! device resolution and makes live claims.

use crate::error::{classify_plan_on, classify_platform, PlanOutcome, PreviewError};
use crate::options::ExecutionManifest;
use crate::planning::{plan_banked, plan_resident, ExecutionPlanningError};
use perchcore_executor::{MemoryBudget, PlanForm};
use seismic::{BackendName, Devices, ExecutorSelector};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadPreview {
    /// The served context ceiling.
    pub context_tokens: u64,
    /// The primary executor a load would open (rank 0 for multi-device loads),
    /// by its cross-process identity.
    pub device: ExecutorSelector,
    /// All active executors a load would open, in rank order (`[device]` for
    /// single-device loads, every participating GPU for sharded loads).
    #[serde(default)]
    pub devices: Vec<ExecutorSelector>,
    pub backend: BackendName,
    /// The load's startup peak claim, across the stores of the executor's
    /// placement: resident weights, initial state, prepared resources and
    /// the startup transient. History growth is elastic and claimed as it
    /// grows, so it is not included.
    pub required_bytes: u64,
    /// The plan form decided once against the live memory budget (`Whole` vs
    /// `Streamed`), stamped onto `ExecutionManifest` before Prepare and Load.
    pub form: PlanForm,
}

fn internal(reason: impl Into<String>) -> PreviewError {
    PreviewError::Internal {
        reason: reason.into(),
    }
}

/// The output of `future`, which a host that does each step in its own
/// thread made of values already computed: it is ready at its first poll.
pub fn now<F: std::future::Future>(future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    match future.as_mut().poll(&mut std::task::Context::from_waker(std::task::Waker::noop())) {
        std::task::Poll::Ready(output) => output,
        std::task::Poll::Pending => panic!("a step done in this thread is ready at once"),
    }
}

impl ExecutionManifest {
    /// Preview a load of this manifest on `catalog`. Only the manifest is read, so a host that
    /// shares its host artifacts elsewhere can still preview.
    pub fn preview(&self, catalog: &Devices) -> Result<LoadPreview, PreviewError> {
        let _planning = seismic::PlanningSession::begin();
        let manifest = self;
        let selected = if !manifest.device_selection.is_single() {
            let candidates = crate::planning::select_mesh_devices(catalog, manifest)
                .map_err(|error| PreviewError::from(classify_platform(error)))?;
            if candidates.len() >= 2 {
                let primary = candidates[0].clone();
                let classify_mesh = |error: ExecutionPlanningError| -> PreviewError {
                    match error {
                        ExecutionPlanningError::Plan(error) => classify_plan_on(
                            error,
                            &primary.reading.topology,
                            &primary.info,
                        )
                        .into(),
                        error => PreviewError::from(PlanOutcome::Internal(error.to_string())),
                    }
                };
                let (target_kv_budget_bytes, _) =
                    crate::planning::requested_kv_plan(manifest, &candidates[0])
                        .map_err(classify_mesh)?;
                let auto_mesh = matches!(
                    manifest.device_selection,
                    crate::options::DeviceSelection::AutoMesh { .. }
                );
                let group_links =
                    if crate::planning::sharded_mesh_unsupported_output_form(&manifest.definition)
                        .is_some()
                    {
                        std::collections::BTreeMap::new()
                    } else {
                        crate::planning::topology_group_links_for(
                            &catalog.topology(),
                            &candidates,
                            auto_mesh,
                        )
                    };
                let mesh_plan = crate::planning::plan_mesh_execution::<
                    perchcore_executor::AssessmentMemoryCharge,
                >(manifest, candidates, group_links, target_kv_budget_bytes)
                .map_err(classify_mesh)?;
                if !mesh_plan.placement.is_single_device() {
                    let bank_floor = if mesh_plan.placement.streamed_experts {
                        mesh_plan.min_streamed_bank_bytes
                    } else {
                        0
                    };
                    let mut total_required: u64 = 0;
                    for (rank, dev) in mesh_plan.devices.iter().enumerate() {
                        let rank_req = mesh_plan
                            .placement
                            .device_weight_bytes
                            .get(rank)
                            .copied()
                            .unwrap_or(0)
                            .saturating_add(
                                mesh_plan
                                    .placement
                                    .device_kv_bytes
                                    .get(rank)
                                    .copied()
                                    .unwrap_or(0),
                            )
                            .saturating_add(
                                mesh_plan
                                    .placement
                                    .device_overlap_bytes
                                    .get(rank)
                                    .copied()
                                    .unwrap_or(0),
                            )
                            .saturating_add(
                                mesh_plan
                                    .per_rank_overhead_bytes
                                    .get(rank)
                                    .copied()
                                    .unwrap_or(0),
                            )
                            .saturating_add(bank_floor);
                        let avail = mesh_plan
                            .budget
                            .devices
                            .get(rank)
                            .map(|d| d.available)
                            .unwrap_or(0);
                        if rank_req > avail {
                            let store = crate::error::device_allocation_store(
                                &catalog.topology(),
                                &dev.info,
                            );
                            return Err(PreviewError::InsufficientMemory {
                                store,
                                memory: crate::error::InsufficientMemory {
                                    required: rank_req,
                                    available: avail,
                                },
                            });
                        }
                        total_required = total_required.saturating_add(rank_req);
                    }
                    let devices: Vec<ExecutorSelector> = mesh_plan
                        .devices
                        .iter()
                        .map(|dev| dev.info.selector())
                        .collect();
                    let device = devices[0];
                    let backend = mesh_plan.devices[0].info.backend();
                    let form = if mesh_plan.placement.streamed_experts {
                        PlanForm::Streamed
                    } else {
                        PlanForm::Whole
                    };
                    return Ok(LoadPreview {
                        context_tokens: manifest.definition.decoder.context_limit,
                        device,
                        devices,
                        backend,
                        required_bytes: total_required,
                        form,
                    });
                }
                // Collapsed to `P == 1`: preview on the exact collapsed device
                // that `search()` and `load_mesh_domain()` target.
                mesh_plan.devices.into_iter().next().expect("P == 1 device")
            } else {
                candidates
                    .into_iter()
                    .next()
                    .ok_or_else(|| internal("mesh device selection returned no devices"))?
            }
        } else {
            crate::planning::select_load_device(catalog, manifest)
                .map_err(|error| PreviewError::from(classify_platform(error)))?
        };
        let backend = selected.info.backend();
        let classify = |error: ExecutionPlanningError| -> PreviewError {
            match error {
                ExecutionPlanningError::Plan(error) => {
                    classify_plan_on(error, &selected.reading.topology, &selected.info).into()
                }
                error => PreviewError::from(PlanOutcome::Internal(error.to_string())),
            }
        };
        let budget = MemoryBudget::of_selected_live(&selected)
            .map_err(|error| PreviewError::from(classify_plan_on(error, &selected.reading.topology, &selected.info)))?;
        let resident = plan_resident(manifest, &selected).map_err(classify)?;
        let (planned, form) = plan_banked::<perchcore_executor::AssessmentMemoryCharge>(
            manifest,
            &selected,
            resident,
            manifest.plan_form,
            &budget,
        )
        .map_err(classify)?;
        let required_bytes = planned
            .charge()
            .startup_required_bytes(&selected.reading.topology, &selected.info)
            .map_err(internal)?;
        let device = selected.info.selector();
        Ok(LoadPreview {
            context_tokens: manifest.definition.decoder.context_limit,
            device,
            devices: vec![device],
            backend,
            required_bytes,
            form,
        })
    }
}
