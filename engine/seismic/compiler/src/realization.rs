//! Demand-driven native realization and opaque handle ownership.
//!
//! Structural candidate domains contain no native artifacts. Preparation
//! hands an exact canonical coordinate to [`Realizer`], which compiles the
//! kernels the member launches. The private registry
//! owns each formed native handle; reconciled candidates retain their exact
//! ordered native set without exposing handles to evaluation or planning.

use crate::errors::PreparationError;
use crate::refinement::ConstructedCandidate;
use seismic_ir::kernel::KernelId;
use seismic_lang::expr::{AnyExpr, ExprArena, PartialAssignment, SymbolValue};
use seismic_native_target::{
    CompatibilityIdentity, DeviceDescription, DeviceDescriptionIdentity, NativeArtifactMetrics,
    NativeCompiler, NativeKernelDescription, TargetFamily,
};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::Arc;

/// Preparation-local exact cache key for a materialized family assignment.
/// The digest remains an external semantic label, but never decides whether
/// two resident requests can share a formed handle.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CandidateRealizationIdentity {
    family_materialization: u64,
    choices: Vec<(crate::refinement::PhysicalChoice, i64)>,
    assignment: [u8; 32],
}

/// An exact family assignment from the checked structural domain.
///
/// The request owns the family and assignment. This lets reconciliation
/// retain the family in its coordinate-exact output.
pub(crate) struct CanonicalRealizationRequest<T: TargetFamily> {
    identity: CandidateRealizationIdentity,
    family: Arc<ConstructedCandidate<T>>,
    assignment: PartialAssignment,
}

impl<T: TargetFamily> CanonicalRealizationRequest<T> {
    /// Consume the domain's coherent checked selection without reconstructing
    /// or revalidating its family/coordinate relationship.
    pub(crate) fn from_checked_candidate(
        read: &crate::candidate_domain::ConstructedCandidateRead<'_, T>,
    ) -> Self {
        let checked = read.candidate();
        let arena = read.arena();
        let family = checked.family().clone();
        let coordinate = checked.coordinate();
        let mut fixed = PartialAssignment::new();
        for (decision, value) in coordinate
            .decision_choices(family.choices())
            .expect("checked physical axes")
        {
            fixed.bind(
                arena.decision_symbol(decision),
                SymbolValue::Int((value).into()),
            );
        }

        let mut digest = Sha256::new();
        digest.update(b"seismic-canonical-realization-assignment-v1");
        for (ordinal, (_, value)) in coordinate.choices().iter().enumerate() {
            digest.update((ordinal as u64).to_le_bytes());
            digest.update(value.to_le_bytes());
        }
        let identity = CandidateRealizationIdentity {
            family_materialization: family.materialization_id(),
            choices: coordinate.choices().to_vec(),
            assignment: digest.finalize().into(),
        };
        Self {
            identity,
            family,
            assignment: fixed,
        }
    }
}

/// Stable lookup key for one emitted kernel template. Coordinate choices do
/// not enter this key: two coordinates reuse an artifact exactly when they
/// select the same original family kernel under the same native compatibility
/// contract.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct NativeArtifactRequestKey {
    compatibility: CompatibilityIdentity,
    family_materialization: u64,
    kernel_ordinal: u32,
}

/// Preparation-local identity of one successfully formed native handle.
/// Matching image digests and reflection do not merge separate formations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct NativeArtifactInstanceId(usize);

/// Read-only native artifact requirements of a candidate, derived exactly as
/// realization derives them.
/// Missing units have unknown formation cost; this does not initiate work.
#[derive(Clone, Debug)]
pub struct NativeRequirements {
    pub required: Vec<NativeArtifactRequestKey>,
    pub missing: Vec<NativeArtifactRequestKey>,
    pub rejected: bool,
}

/// A deterministic, candidate-specific post-reflection rejection. These are
/// cached. NativeCompilationError is deliberately absent and always remains a
/// retryable preparation/service failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidateRejection {
    reason: String,
}

impl CandidateRejection {
    pub(crate) fn new(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
        }
    }

    pub fn reason(&self) -> &str {
        &self.reason
    }
}

/// Every kernel a member launches, in first-launch order without duplicates.
/// Each of these kernels is realized.
fn member_kernels<T: TargetFamily>(family: &ConstructedCandidate<T>) -> Vec<KernelId> {
    let mut kernels = Vec::new();
    for launch in family.schedule().launches() {
        if !kernels.contains(&launch.kernel) {
            kernels.push(launch.kernel);
        }
    }
    kernels
}

/// Handle-free dense native set. `kernels` is in first-launch order and
/// retains each original KernelId, which is the exact remap later executable
/// translation consumes.
#[derive(Debug)]
pub(crate) struct RealizedNativeSet<T: TargetFamily> {
    identity: CandidateRealizationIdentity,
    kernels: Box<[RealizedKernel<T>]>,
}

#[derive(Debug)]
struct RealizedKernel<T: TargetFamily> {
    original: KernelId,
    instance: NativeArtifactInstanceId,
    description: NativeKernelDescription<T>,
}

impl<T: TargetFamily> RealizedNativeSet<T> {
    pub(crate) fn assignment_identity(&self) -> [u8; 32] {
        self.identity.assignment
    }

    pub(crate) fn descriptions(
        &self,
    ) -> impl ExactSizeIterator<Item = &NativeKernelDescription<T>> {
        self.kernels.iter().map(|kernel| &kernel.description)
    }

    pub(crate) fn description(&self, original: KernelId) -> Option<&NativeKernelDescription<T>> {
        self.kernels
            .iter()
            .find(|kernel| kernel.original == original)
            .map(|kernel| &kernel.description)
    }

    pub(crate) fn native_kernel_index(&self, original: KernelId) -> Option<u32> {
        self.kernels
            .iter()
            .position(|kernel| kernel.original == original)
            .map(|index| u32::try_from(index).expect("native kernel count exceeds u32"))
    }

    pub(crate) fn retained_metadata_bytes(&self) -> usize {
        std::mem::size_of_val(self)
            .saturating_add(std::mem::size_of_val(self.kernels.as_ref()))
            .saturating_add(
                self.identity.choices.capacity()
                    * std::mem::size_of::<(crate::refinement::PhysicalChoice, i64)>(),
            )
    }

    pub(crate) fn artifact_instances(
        &self,
    ) -> impl ExactSizeIterator<Item = NativeArtifactInstanceId> + '_ {
        self.kernels.iter().map(|kernel| kernel.instance)
    }
}

pub(crate) struct RealizedCandidate<O> {
    reconciled: Arc<O>,
}

impl<O> RealizedCandidate<O> {
    pub(crate) fn reconciled(&self) -> &Arc<O> {
        &self.reconciled
    }
}

pub(crate) enum RealizationOutcome<O> {
    Ready {
        candidate: Arc<RealizedCandidate<O>>,
        newly_formed: NativeArtifactMetrics,
    },
    Rejected {
        rejection: Arc<CandidateRejection>,
        newly_formed: NativeArtifactMetrics,
    },
}

/// A failed candidate attempt may already have formed and retained earlier
/// kernels. Return their resource use so preparation cannot silently lose it.
#[derive(Debug)]
pub(crate) struct RealizationFailure {
    pub(crate) error: PreparationError,
    pub(crate) newly_formed: NativeArtifactMetrics,
}

enum CachedCandidate<O> {
    Ready(Arc<RealizedCandidate<O>>),
    Rejected(Arc<CandidateRejection>),
}

pub(crate) enum NativeReconciliationError {
    Rejected(CandidateRejection),
    Preparation(PreparationError),
}

/// Complete owned input to the one post-reflection reconciliation transition.
/// It carries the same checked family and exact assignment used to derive the
/// dense native set, so an output can retain them without reconstructing or
/// re-identifying the candidate.
pub(crate) struct ReconciliationInput<T: TargetFamily> {
    family: Arc<ConstructedCandidate<T>>,
    assignment: PartialAssignment,
    native: Arc<RealizedNativeSet<T>>,
}

impl<T: TargetFamily> ReconciliationInput<T> {
    pub(crate) fn into_parts(
        self,
    ) -> (
        Arc<ConstructedCandidate<T>>,
        PartialAssignment,
        Arc<RealizedNativeSet<T>>,
    ) {
        (self.family, self.assignment, self.native)
    }
}

/// The one compiler-owned post-reflection legality transition used by a
/// Realizer. Keeping it in the service object makes cached rejection
/// independent of whichever search strategy requested a coordinate.
pub(crate) trait NativeCandidateReconciler<T: TargetFamily> {
    type Output;

    fn reconcile(
        &mut self,
        arena: &mut ExprArena,
        input: ReconciliationInput<T>,
    ) -> Result<Self::Output, NativeReconciliationError>;
}

/// Demand-driven native formation for one target/compiler/context triple.
/// These live services and the sole handle registry never cross into the
/// structural domain, evaluator, or planner.
pub(crate) struct Realizer<
    'a,
    T: TargetFamily,
    C: NativeCompiler<T>,
    R: NativeCandidateReconciler<T>,
> {
    compiler: &'a C,
    context: &'a C::Context,
    target: &'a DeviceDescription<T>,
    reconciler: R,
    registry: RealizationRegistry<T, C::Handle>,
    candidates: HashMap<CandidateRealizationIdentity, CachedCandidate<R::Output>>,
}

impl<'a, T, C, R> Realizer<'a, T, C, R>
where
    T: TargetFamily,
    C: NativeCompiler<T>,
    R: NativeCandidateReconciler<T>,
{
    pub(crate) fn new(
        compiler: &'a C,
        context: &'a C::Context,
        target: &'a DeviceDescription<T>,
        reconciler: R,
    ) -> Self {
        Self {
            compiler,
            context,
            target,
            reconciler,
            registry: RealizationRegistry::new(target.identity().clone()),
            candidates: HashMap::new(),
        }
    }

    pub(crate) fn inspect(
        &self,
        arena: &ExprArena,
        request: &CanonicalRealizationRequest<T>,
    ) -> NativeRequirements {
        arena.view(AnyExpr::Bool(request.family.hard_constraints()));
        let required = member_kernels(&request.family)
            .into_iter()
            .map(|original| NativeArtifactRequestKey {
                compatibility: self.target.compatibility_identity().clone(),
                family_materialization: request.identity.family_materialization,
                kernel_ordinal: original.ordinal(),
            })
            .collect::<Vec<_>>();
        let missing = required
            .iter()
            .filter(|key| !self.registry.artifact_requests.contains_key(*key))
            .cloned()
            .collect();
        NativeRequirements {
            required,
            missing,
            rejected: matches!(
                self.candidates.get(&request.identity),
                Some(CachedCandidate::Rejected(_))
            ),
        }
    }

    /// Realizes every kernel the member launches.
    /// Reconciliation is the sole post-reflection eligibility transition:
    /// returning Rejected caches that deterministic result, while every
    /// native infrastructure error returns before the candidate cache changes.
    pub(crate) fn realize(
        &mut self,
        arena: &mut ExprArena,
        request: CanonicalRealizationRequest<T>,
    ) -> Result<RealizationOutcome<R::Output>, RealizationFailure> {
        // Validate the authoritative arena even on a candidate-cache hit.
        // Reconciled outputs may retain nodes added to this arena, so serving
        // them under a different arena would violate their identity contract.
        arena.view(AnyExpr::Bool(request.family.hard_constraints()));
        if let Some(cached) = self.candidates.get(&request.identity) {
            return Ok(match cached {
                CachedCandidate::Ready(candidate) => RealizationOutcome::Ready {
                    candidate: candidate.clone(),
                    newly_formed: empty_metrics(),
                },
                CachedCandidate::Rejected(rejection) => RealizationOutcome::Rejected {
                    rejection: rejection.clone(),
                    newly_formed: empty_metrics(),
                },
            });
        }

        let CanonicalRealizationRequest {
            identity,
            family,
            assignment,
        } = request;
        let (native, formed) = {
            let originals = member_kernels(&family);
            let mut formed = empty_metrics();
            let mut realized = Vec::with_capacity(originals.len());
            for original in originals {
                let kernel = family.executable().kernels().kernel(original);
                let key = NativeArtifactRequestKey {
                    compatibility: self.target.compatibility_identity().clone(),
                    family_materialization: identity.family_materialization,
                    kernel_ordinal: original.ordinal(),
                };
                let instance = if let Some(instance) = self.registry.artifact_requests.get(&key) {
                    *instance
                } else {
                    let (native, metrics) = crate::implementation::native::realize_kernel(
                        self.compiler,
                        self.context,
                        kernel,
                        self.target,
                    )
                    .map_err(|error| RealizationFailure {
                        error,
                        newly_formed: formed,
                    })?;
                    add_metrics(&mut formed, metrics).map_err(|error| RealizationFailure {
                        error,
                        newly_formed: formed,
                    })?;
                    let instance = self
                        .registry
                        .artifacts
                        .retain_one(self.target.compatibility_identity(), native, metrics)
                        .map_err(|error| RealizationFailure {
                            error,
                            newly_formed: formed,
                        })?;
                    self.registry.artifact_requests.insert(key, instance);
                    instance
                };
                let description = self
                    .registry
                    .artifacts
                    .description(instance)
                    .unwrap_or_else(|| panic!("artifact request cache references absent storage"))
                    .clone();
                realized.push(RealizedKernel {
                    original,
                    instance,
                    description,
                });
            }
            let native = Arc::new(RealizedNativeSet {
                identity: identity.clone(),
                kernels: realized.into_boxed_slice(),
            });
            (native, formed)
        };
        let reconciliation = ReconciliationInput {
            family,
            assignment,
            native,
        };
        let reconciled = match self.reconciler.reconcile(arena, reconciliation) {
            Ok(reconciled) => reconciled,
            Err(NativeReconciliationError::Rejected(rejection)) => {
                let rejection = Arc::new(rejection);
                self.candidates
                    .insert(identity, CachedCandidate::Rejected(rejection.clone()));
                return Ok(RealizationOutcome::Rejected {
                    rejection,
                    newly_formed: formed,
                });
            }
            Err(NativeReconciliationError::Preparation(error)) => {
                return Err(RealizationFailure {
                    error,
                    newly_formed: formed,
                });
            }
        };
        let candidate = Arc::new(RealizedCandidate {
            reconciled: Arc::new(reconciled),
        });
        let replaced = self
            .candidates
            .insert(identity, CachedCandidate::Ready(candidate.clone()));
        assert!(
            replaced.is_none(),
            "cached candidate changed after realization"
        );
        Ok(RealizationOutcome::Ready {
            candidate,
            newly_formed: formed,
        })
    }

    pub(crate) fn registry(&self) -> &RealizationRegistry<T, C::Handle> {
        &self.registry
    }
}

fn empty_metrics() -> NativeArtifactMetrics {
    NativeArtifactMetrics {
        compilation_ns: 0,
        code_bytes: 0,
        metadata_bytes: 0,
    }
}

fn add_metrics(
    total: &mut NativeArtifactMetrics,
    artifact: NativeArtifactMetrics,
) -> Result<(), PreparationError> {
    let overflow = |quantity: &'static str| {
        PreparationError::NativeCompilation(
            seismic_native_target::NativeCompilationError::ToolchainResourceExhausted(format!(
                "aggregate native {quantity} exceeds u64"
            )),
        )
    };
    let compilation_ns = total
        .compilation_ns
        .checked_add(artifact.compilation_ns)
        .ok_or_else(|| overflow("compilation duration in nanoseconds"))?;
    let code_bytes = total
        .code_bytes
        .checked_add(artifact.code_bytes)
        .ok_or_else(|| overflow("code size in bytes"))?;
    let metadata_bytes = total
        .metadata_bytes
        .checked_add(artifact.metadata_bytes)
        .ok_or_else(|| overflow("metadata size in bytes"))?;
    *total = NativeArtifactMetrics {
        compilation_ns,
        code_bytes,
        metadata_bytes,
    };
    Ok(())
}

/// The sole owner of candidate-native handles before materialization.
///
/// `artifacts` retains formed native instances and `artifact_requests` owns
/// canonical request reuse. Candidates carry their reconciled native set.
#[derive(Debug)]
pub(crate) struct RealizationRegistry<T: TargetFamily, H> {
    device: DeviceDescriptionIdentity,
    artifacts: NativeArtifactStore<T, H>,
    artifact_requests: HashMap<NativeArtifactRequestKey, NativeArtifactInstanceId>,
}

/// Every formed request has a resident handle. Request-cache reuse shares
/// that instance without treating artifact digests as handle identity.
#[derive(Debug)]
struct NativeArtifactStore<T: TargetFamily, H> {
    by_instance: Vec<ResidentArtifact<T, H>>,
}

#[derive(Debug)]
struct ResidentArtifact<T: TargetFamily, H> {
    kernel: Arc<seismic_native_target::NativeKernel<T, H>>,
    metrics: NativeArtifactMetrics,
}

impl<T: TargetFamily, H> NativeArtifactStore<T, H> {
    fn new() -> Self {
        Self {
            by_instance: Vec::new(),
        }
    }

    fn retain_one(
        &mut self,
        compatibility: &CompatibilityIdentity,
        kernel: seismic_native_target::NativeKernel<T, H>,
        metrics: NativeArtifactMetrics,
    ) -> Result<NativeArtifactInstanceId, PreparationError> {
        let description = kernel.description();
        if &description.identity.compatibility != compatibility {
            return Err(PreparationError::InvalidCandidateDomain(format!(
                "constructed implementation contains a native artifact for another compatibility domain"
            )));
        }
        let instance = NativeArtifactInstanceId(self.by_instance.len());
        self.by_instance.push(ResidentArtifact {
            kernel: Arc::new(kernel),
            metrics,
        });
        Ok(instance)
    }

    fn get(
        &self,
        instance: NativeArtifactInstanceId,
    ) -> Option<Arc<seismic_native_target::NativeKernel<T, H>>> {
        self.by_instance
            .get(instance.0)
            .map(|artifact| artifact.kernel.clone())
    }

    fn description(
        &self,
        instance: NativeArtifactInstanceId,
    ) -> Option<&NativeKernelDescription<T>> {
        self.by_instance
            .get(instance.0)
            .map(|artifact| artifact.kernel.description())
    }
}

impl<T: TargetFamily, H> RealizationRegistry<T, H> {
    /// Union of the policy's native instances, excluding resident search losers
    /// and counting request-cache reuse once. Formation time is not retained storage.
    pub(crate) fn retained_sizes<'a>(
        &self,
        instances: impl IntoIterator<Item = NativeArtifactInstanceId>,
    ) -> (u64, u64) {
        let mut seen = std::collections::HashSet::new();
        let mut code = 0u64;
        let mut metadata = 0u64;
        for instance in instances {
            if seen.insert(instance) {
                let artifact = self
                    .artifacts
                    .by_instance
                    .get(instance.0)
                    .expect("retained policy references a realized native artifact");
                code = code.saturating_add(artifact.metrics.code_bytes);
                metadata = metadata.saturating_add(artifact.metrics.metadata_bytes);
            }
        }
        (code, metadata)
    }

    pub(crate) fn new(device: DeviceDescriptionIdentity) -> Self {
        Self {
            device,
            artifacts: NativeArtifactStore::new(),
            artifact_requests: HashMap::new(),
        }
    }

    pub(crate) fn resolve(
        &self,
        device: &DeviceDescriptionIdentity,
        native: &RealizedNativeSet<T>,
    ) -> Vec<Arc<seismic_native_target::NativeKernel<T, H>>> {
        assert_eq!(
            device, &self.device,
            "planned policy and realization registry have different devices"
        );
        native
            .kernels
            .iter()
            .map(|realized| {
                let request = NativeArtifactRequestKey {
                    compatibility: realized.description.identity.compatibility.clone(),
                    family_materialization: native.identity.family_materialization,
                    kernel_ordinal: realized.original.ordinal(),
                };
                assert_eq!(
                    self.artifact_requests.get(&request),
                    Some(&realized.instance),
                    "native candidate does not belong to this realization registry"
                );
                let kernel = self
                    .artifacts
                    .get(realized.instance)
                    .expect("native candidate references an absent artifact");
                assert_eq!(
                    kernel.description(),
                    &realized.description,
                    "native instance differs from its reconciled reflection"
                );
                kernel
            })
            .collect()
    }
}
