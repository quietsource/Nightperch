//! Configuration split by authority and resolution time.
//!
//! Package selection is resolved by the host. Model policy is resolved against
//! a validated family definition. The resulting execution manifest is the only value
//! transported into the numerical worker.

use perchcore_artifacts::{Package, PackageIdentity, PackageManifest};
use perchcore_chat::generation::MethodPolicy;
use perchcore_executor::{
    ExecutionPath, MAX_DRAFT_PROPOSALS, ResourcePlan, TuningSettings,
    platform::{DeviceRequest, ReleaseRate},
};
use perchcore_family_contracts::{DraftVariant, HeadHistory, ModelDefinition, ModelFamily};
use perchcore_generation::{DFlash, Method, Mtp, Plain};
pub use perchcore_generation::{DraftBudget, DraftPolicy};

use crate::census::AllocationCensus;
use perchcore_scheduler::ServiceLimits;
use perchcore_state::KvCodec;
use serde::{Deserialize, Serialize};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

/// The standalone engine's service limits. Loading and metadata-only
/// assessment use the same token and time-share policy.
pub fn standard_service_limits() -> ServiceLimits {
    ServiceLimits {
        prefill: perchcore_scheduler::PrefillAllowance::Auto,
        decode_tokens: 32,
        decode_share: 0.5,
        locality_seconds: 1.0,
        conversations: std::num::NonZeroUsize::MIN,
    }
}

/// The conversations a serving profile decodes at once, which assessment
/// estimates its decode speed at (device topology spec §2.14): a profile
/// serves one conversation, so its speed is that conversation's.
pub const PROFILE_SEQUENCES: u32 = 1;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProjectorSelection {
    Discover,
    Disabled,
    Explicit(PathBuf),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackageOptions {
    /// Target GGUF file(s) in shard order: one file for an unsplit GGUF or a
    /// standard-named split's first shard, or every shard explicitly.
    pub target_shards: Vec<PathBuf>,
    pub projector: ProjectorSelection,
    /// A separate draft model (DFlash, DSpark) for the target.
    pub draft: Option<PathBuf>,
}

impl PackageOptions {
    pub fn single(
        target: PathBuf,
        projector: ProjectorSelection,
        draft: Option<PathBuf>,
    ) -> Self {
        Self {
            target_shards: vec![target],
            projector,
            draft,
        }
    }

    pub fn target(&self) -> &Path {
        self.target_shards
            .first()
            .map(PathBuf::as_path)
            .unwrap_or_else(|| Path::new(""))
    }

    pub fn open(&self) -> Result<Package, perchcore_artifacts::Error> {
        let package = match &self.projector {
            ProjectorSelection::Discover => {
                Package::open_target_shards_discovering_projector(&self.target_shards)
            }
            ProjectorSelection::Disabled => {
                Package::open_target_shards(&self.target_shards, None)
            }
            ProjectorSelection::Explicit(projector) => {
                Package::open_target_shards(&self.target_shards, Some(projector))
            }
        }?;
        match &self.draft {
            Some(draft) => package.with_draft(draft),
            None => Ok(package),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub enum ModelMethod {
    /// A package's separate draft when it has one, else its draft head,
    /// else plain generation.
    #[default]
    Auto,
    Plain,
    Mtp,
    /// A separate draft of the named variant. The draft's own definition
    /// decides its variant; requesting one the package's draft is not fails.
    DFlash,
    DSpark,
    DFlash2,
    LiLiCorr,
}

impl ModelMethod {
    /// The separate-draft variant this method requests, if it requests one.
    pub fn draft_variant(self) -> Option<DraftVariant> {
        match self {
            Self::DFlash => Some(DraftVariant::DFlash),
            Self::DSpark => Some(DraftVariant::DSpark),
            Self::DFlash2 => Some(DraftVariant::DFlash2),
            Self::LiLiCorr => Some(DraftVariant::LiLiCorr),
            Self::Auto | Self::Plain | Self::Mtp => None,
        }
    }

    /// Every method, in the order a host lists them.
    pub const ALL: [Self; 7] = [
        Self::Auto,
        Self::Plain,
        Self::Mtp,
        Self::DFlash,
        Self::DSpark,
        Self::DFlash2,
        Self::LiLiCorr,
    ];

    /// The method's name, as a host takes it and reports what it serves.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Plain => "plain",
            Self::Mtp => "mtp",
            Self::DFlash => "dflash",
            Self::DSpark => "dspark",
            Self::DFlash2 => "dflash2",
            Self::LiLiCorr => "lilicorr",
        }
    }

    /// The method of `name` (`name`'s inverse).
    pub fn named(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|method| method.name() == name)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ModelPolicy {
    /// How each round takes the proposals it generates and offers to
    /// verification. None with an explicit `mtp_proposals` generates and
    /// offers that whole width every round. None without one is adaptive.
    pub draft_policy: Option<DraftPolicy>,
    pub method: ModelMethod,
    /// Explicit proposal width of the drafter (MTP or DFlash) for both greedy
    /// and sampled requests. When absent, the width is the widest the drafter
    /// has: all a separate draft's block holds, or all a head chains.
    pub mtp_proposals: Option<u8>,
    /// The host's KV policy for unrounded per-token history, when named;
    /// the serving default otherwise. The model's rounded rows keep their
    /// own store, and a lossy policy named for them is refused
    /// (`perchcore_state::kv_codec_policy`).
    #[serde(serialize_with = "optional_kv_codec")]
    pub kv_codec: Option<KvCodec>,
    /// Queue each plain decode step's successor on the device before the
    /// step completes (cross-step pipelining).
    pub lookahead: bool,
    /// Rows one launch may export full logits for: zero for serving, which
    /// never reads them; set by diagnostics that do.
    pub exported_logits_rows: usize,
    /// The caller's numerical requirement (α and the allowed deviation
    /// classes); the engine's standard profile when absent.
    pub numerical_profile: Option<perchcore_executor::NumericalProfile>,
    /// An optional bound on the load's weights, one kind at once
    /// ([`perchcore_executor::WeightBound`]): a weight cap bounds every weight
    /// byte the load holds, wherever it lies, its expert bank growing no
    /// further than the cap holds and a host tier holding what it leaves
    /// beside the bank at its ceiling, its landing reserve aside as staging;
    /// a device room bounds only what the device holds, a discrete GPU's host
    /// tier sized by host memory alone (`ExecutionPlanDraft::bank_ceiling`).
    pub weight_bound: Option<perchcore_executor::WeightBound>,
    /// Record every decode-form step's choices and every row's selection key
    /// of every expert at each streamed layer, and its front rows' verdicts
    /// (`ExecutorDomain::take_routes`): a diagnostic, which only a streamed
    /// load serves; none for serving.
    pub record_routes: bool,
}

impl Default for ModelPolicy {
    fn default() -> Self {
        Self {
            method: ModelMethod::Auto,
            draft_policy: None,
            mtp_proposals: None,
            kv_codec: None,
            lookahead: true,
            exported_logits_rows: 0,
            numerical_profile: None,
            weight_bound: None,
            record_routes: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ResolvedMethod {
    Plain,
    Mtp {
        greedy_proposals: u8,
        sampled_proposals: u8,
        /// The history the bound draft head reads: its own, primed from
        /// committed rows, or the target's, which it never primes.
        history: HeadHistory,
    },
    /// A separate draft drafting `proposals` tokens per block.
    DFlash {
        proposals: u8,
    },
}

impl ResolvedMethod {
    /// The widest draft any request may use: the head graphs are sealed for
    /// every width up to it. Zero for plain generation.
    pub fn proposals(self) -> usize {
        match self {
            Self::Plain => 0,
            Self::Mtp {
                greedy_proposals,
                sampled_proposals,
                ..
            } => usize::from(greedy_proposals.max(sampled_proposals)),
            Self::DFlash { proposals } => usize::from(proposals),
        }
    }

    pub const fn policy(self) -> MethodPolicy {
        match self {
            Self::Plain => MethodPolicy::Plain,
            Self::Mtp {
                greedy_proposals,
                sampled_proposals,
                ..
            } => MethodPolicy::Mtp {
                greedy_proposals,
                sampled_proposals,
            },
            Self::DFlash { proposals } => MethodPolicy::DFlash { proposals },
        }
    }

    pub fn factory(self, artifact_identity: &str) -> Result<Arc<dyn Method>, String> {
        match self {
            Self::Plain => Ok(Arc::new(Plain)),
            Self::Mtp { history, .. } => {
                Ok(Arc::new(mtp(history, artifact_identity, self.proposals())?))
            }
            Self::DFlash { .. } => Ok(Arc::new(DFlash::new(artifact_identity, self.proposals())?)),
        }
    }

    /// Cap this resolved method's proposal counts to at most `max_proposals`,
    /// matching what the loaded executor domain actually prepared (e.g. after
    /// a tight-memory `decode_rows` step-down from 16 to 8).
    pub fn capped_to(self, max_proposals: u8) -> Self {
        if max_proposals == 0 {
            return Self::Plain;
        }
        match self {
            Self::Plain => Self::Plain,
            Self::Mtp {
                greedy_proposals,
                sampled_proposals,
                history,
            } => Self::Mtp {
                greedy_proposals: greedy_proposals.min(max_proposals),
                sampled_proposals: sampled_proposals.min(max_proposals),
                history,
            },
            Self::DFlash { proposals } => Self::DFlash {
                proposals: proposals.min(max_proposals),
            },
        }
    }

    /// The definition a load of this method executes: it carries at most
    /// the drafter the method runs (a plain load keeps its draft head, which
    /// it never selects).
    pub fn executed(self, definition: ModelDefinition) -> ModelDefinition {
        match self {
            Self::DFlash { .. } => ModelDefinition {
                head: None,
                ..definition
            },
            Self::Plain | Self::Mtp { .. } => ModelDefinition {
                draft: None,
                ..definition
            },
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedModelPolicy {
    pub draft_policy: Option<DraftPolicy>,
    pub method: ResolvedMethod,
    #[serde(with = "KvCodecEncoding")]
    pub kv_codec: KvCodec,
    pub lookahead: bool,
    pub exported_logits_rows: usize,
    /// The caller's profile, checked before device opening.
    pub numerical_profile: Option<perchcore_executor::NumericalProfile>,
    /// The caller's bound on the load's weights (`ModelPolicy::weight_bound`).
    pub weight_bound: Option<perchcore_executor::WeightBound>,
    /// Whether the load records its routing (`ModelPolicy::record_routes`).
    pub record_routes: bool,
}

impl ResolvedModelPolicy {
    /// The method a load of this policy serves its decode with, of the
    /// definition it resolved against: plain, the head's MTP, or a separate
    /// draft's own variant. A drafter that could not be admitted resolves as
    /// plain (`ModelPolicy::resolve_admitted`), so a host reporting this
    /// reports a load that drafts with nothing.
    pub fn served_method(&self, definition: &ModelDefinition) -> Result<ModelMethod, String> {
        match self.method {
            ResolvedMethod::Plain => Ok(ModelMethod::Plain),
            ResolvedMethod::Mtp { .. } => Ok(ModelMethod::Mtp),
            ResolvedMethod::DFlash { .. } => {
                let variant = definition
                    .draft
                    .as_ref()
                    .ok_or("a separate-draft method resolved without the package's draft")?
                    .method
                    .variant();
                ModelMethod::ALL
                    .into_iter()
                    .find(|method| method.draft_variant() == Some(variant))
                    .ok_or_else(|| format!("no method names the {variant} draft"))
            }
        }
    }

    /// The method a load of this policy serves with, of a load that
    /// `fronts` where it does (`perchcore_executor::ExecutorDomain::fronts`):
    /// there its MTP head of its own history drafts nothing, its
    /// generations decoding in front passes (`Mtp::fronting`), whatever the
    /// draft policy.
    pub fn factory(&self, artifact_identity: &str, fronts: bool) -> Result<Arc<dyn Method>, String> {
        self.factory_with_verify_limit(artifact_identity, fronts, self.method.proposals())
    }

    /// Like [`Self::factory`], allowing adaptive block drafters (`DFlash` /
    /// `DSpark`) to verify up to `max_verify` proposals (e.g. `15` for
    /// zero-cost PLD leaf-grafting) when the prepared executor domain supports
    /// that linear verify width.
    pub fn factory_with_verify_limit(
        &self,
        artifact_identity: &str,
        fronts: bool,
        max_verify: usize,
    ) -> Result<Arc<dyn Method>, String> {
        self.factory_for_domain(artifact_identity, fronts, max_verify, None, false, None)
    }

    pub fn factory_for_domain(
        &self,
        artifact_identity: &str,
        fronts: bool,
        max_verify: usize,
        max_entry_rows: Option<usize>,
        defer_prefill_priming: bool,
        head_window: Option<usize>,
    ) -> Result<Arc<dyn Method>, String> {
        if fronts {
            let ResolvedMethod::Mtp { history, .. } = self.method else {
                return Err("a load fronts only through its MTP head".into());
            };
            let mut method = mtp(history, artifact_identity, self.method.proposals())?.fronting()?;
            if let Some(cap) = max_entry_rows {
                method = method.with_max_entry_rows(cap);
            }
            return Ok(Arc::new(method));
        }
        match (self.method, self.draft_policy) {
            (ResolvedMethod::Mtp { history, .. }, policy) => {
                let mut method = mtp(history, artifact_identity, self.method.proposals())?;
                if let Some(cap) = max_entry_rows {
                    method = if defer_prefill_priming {
                        method.with_deferred_prefill_priming(cap)
                    } else {
                        method.with_max_entry_rows(cap)
                    };
                }
                Ok(Arc::new(match policy {
                    Some(DraftPolicy::Fixed(budget)) => method.with_budget(budget)?,
                    Some(DraftPolicy::Adaptive) => method.adaptive(),
                    None => method,
                }))
            }
            (ResolvedMethod::DFlash { .. }, policy) => {
                let proposals = self.method.proposals();
                let mut method = DFlash::new(artifact_identity, proposals)?;
                if let Some(window) = head_window {
                    method = method.with_history_window(window);
                }
                if let Some(cap) = max_entry_rows {
                    method = if defer_prefill_priming {
                        method.with_deferred_prefill_priming(cap)
                    } else {
                        method.with_max_entry_rows(cap)
                    };
                }
                Ok(Arc::new(match policy {
                    Some(DraftPolicy::Fixed(budget)) => method.with_budget(budget)?,
                    Some(DraftPolicy::Adaptive) => method
                        .with_max_verify_proposals(max_verify.max(proposals))?
                        .adaptive(),
                    None => method,
                }))
            }
            _ => self.method.factory(artifact_identity),
        }
    }

    /// Align this resolved policy with the drafting width actually prepared by
    /// the loaded executor domain (`ExecutorDomain::execution_method`), so
    /// generation never proposes a block width the loaded graphs did not seal.
    pub fn capped_to_execution_method(
        &self,
        prepared: perchcore_executor::PlannedMethod,
    ) -> Self {
        let cap_usize = prepared.draft_rows().min(usize::from(u8::MAX));
        let cap = cap_usize as u8;
        let method = self.method.capped_to(cap);
        let draft_policy = self.draft_policy.map(|policy| match policy {
            DraftPolicy::Adaptive => DraftPolicy::Adaptive,
            DraftPolicy::Fixed(budget) => {
                let generated = budget.generated.min(cap_usize);
                let verified = budget.verified.min(generated);
                DraftPolicy::Fixed(DraftBudget {
                    generated,
                    verified: if generated == 0 { 0 } else { verified.max(1) },
                })
            }
        });
        Self {
            method,
            draft_policy,
            ..self.clone()
        }
    }
}

impl ModelPolicy {
    /// Optional draft admission is host policy, never a numerical model
    /// property: when the package's separate draft is unavailable, `Auto` (and
    /// `Mtp` on a target without its own draft head) resolves as plain
    /// generation, while an explicitly requested separate-draft method
    /// (`DFlash`, `DSpark`, `DFlash2`, `LiLiCorr`) fails instead of silently
    /// downgrading. Assessment reports that drafter `Rejected` from the same
    /// binding.
    pub(crate) fn resolve_admitted(
        &self,
        definition: &ModelDefinition,
        draft_unavailable: Option<&crate::host::DraftUnavailable>,
    ) -> Result<ResolvedModelPolicy, String> {
        if let Some(reason) = draft_unavailable {
            if let Some(variant) = self.method.draft_variant() {
                return Err(format!(
                    "{variant} draft requested, but the package's draft is unavailable: {reason}"
                ));
            }
            let drafts_with_separate = match self.method {
                ModelMethod::Auto => true,
                ModelMethod::Mtp => definition.head.is_none(),
                ModelMethod::Plain => false,
                ModelMethod::DFlash
                | ModelMethod::DSpark
                | ModelMethod::DFlash2
                | ModelMethod::LiLiCorr => unreachable!("handled by draft_variant"),
            };
            if drafts_with_separate {
                return Self {
                    method: ModelMethod::Plain,
                    draft_policy: None,
                    mtp_proposals: None,
                    ..self.clone()
                }
                .resolve(definition);
            }
        }
        self.resolve(definition)
    }

    pub fn resolve(&self, definition: &ModelDefinition) -> Result<ResolvedModelPolicy, String> {
        definition.validate().map_err(|error| error.to_string())?;
        let method = resolve_method(self.method, self.mtp_proposals, definition)?;
        if let Some(policy) = &self.draft_policy {
            if method == ResolvedMethod::Plain {
                return Err("draft_policy requires an admitted speculative method".into());
            }
            if let DraftPolicy::Fixed(budget) = policy {
                budget.validate(method.proposals())?;
            }
        }
        if let Some(profile) = &self.numerical_profile {
            profile.resolve()?;
        }
        // A drafter given neither a width nor a budget chooses each round's
        // budget itself. An explicit width alone is that fixed width.
        let adaptive = method != ResolvedMethod::Plain
            && self.mtp_proposals.is_none()
            && self.draft_policy.is_none();
        Ok(ResolvedModelPolicy {
            draft_policy: if adaptive {
                Some(DraftPolicy::Adaptive)
            } else {
                self.draft_policy
            },
            method,
            kv_codec: perchcore_state::kv_codec_policy(&definition.decoder, self.kv_codec)?,
            // A per-layer entry gathers host-table rows by host tokens, so
            // its steps cannot chain on device-selected tokens.
            lookahead: self.lookahead && definition.decoder.entry.per_layer.is_none(),
            exported_logits_rows: self.exported_logits_rows,
            numerical_profile: self.numerical_profile.clone(),
            weight_bound: self.weight_bound,
            record_routes: self.record_routes,
        })
    }
}

/// Unified single- or multi-device selection carried on [`ExecutionManifest`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeviceSelection {
    /// Single-device execution (`P == 1`) via [`DeviceRequest`].
    Single(DeviceRequest),
    /// Explicit ordered list of devices (`P >= 1`) forming a unified mesh.
    Mesh(Vec<seismic::ExecutorSelector>),
    /// Automatic multi-device selection across all usable GPUs of `backend`
    /// (or the first usable backend when `None`).
    AutoMesh {
        backend: Option<seismic::BackendName>,
    },
}

impl Default for DeviceSelection {
    fn default() -> Self {
        Self::Single(DeviceRequest::Automatic)
    }
}

impl DeviceSelection {
    /// True iff this selection explicitly targets a single device (`P == 1`).
    pub fn is_single(&self) -> bool {
        match self {
            Self::Single(_) => true,
            Self::Mesh(selectors) => selectors.len() <= 1,
            Self::AutoMesh { .. } => false,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct ExecutionManifest {
    pub package: PackageManifest,
    pub definition: ModelDefinition,
    pub model: ResolvedModelPolicy,
    pub service: ServiceLimits,
    pub path: ExecutionPath,
    pub device: DeviceRequest,
    /// Multi-device or single-device selection (`DeviceSelection::Single(device)`
    /// for `P == 1`).
    pub device_selection: DeviceSelection,
    /// The kernel cache directory the host names; `None` caches nothing.
    pub kernel_cache: Option<PathBuf>,
    /// The model store of the opened target (`Package::store`): where the
    /// measurement job reads the store's line and a streamed load prices
    /// its reads. None of a manifest no package was opened for (an
    /// assessment's, of headers), which no load is resolved from.
    pub model_store: Option<PathBuf>,
    /// The machine's page-release rate, which a load's searches price giving
    /// memory back by.
    pub release: ReleaseRate,
    /// How the model's Prepare tunes, and the budget its load reads records
    /// under: [`TuningSettings::STANDARD`] unless a diagnostic host chooses
    /// a budget or fresh tuning. A load never searches and reads stored
    /// records whether or not its Prepare searched afresh.
    pub tuning: TuningSettings,
    /// Where the Prepare and the load each append their tuning trace (JSON
    /// Lines); `None` records none.
    pub tuning_trace: Option<PathBuf>,
    /// The plan form decided once at load preview (`Whole` vs `Streamed`),
    /// stamped onto the manifest before Prepare/Load so both tune and execute
    /// the exact same form. `None` when not yet decided.
    pub plan_form: Option<perchcore_executor::PlanForm>,
    /// User-configured RAM/VRAM limits overlaid onto the worker's device catalog
    /// so service assessment, preview, and worker runtime enforcement share the
    /// exact same limits.
    #[serde(default)]
    pub memory_limits: seismic::MemoryLimits,
}

fn canonical_device_for_selection(selection: &DeviceSelection) -> Option<DeviceRequest> {
    match selection {
        DeviceSelection::Single(req) => Some(*req),
        DeviceSelection::Mesh(selectors) => {
            selectors.first().copied().map(DeviceRequest::Selector)
        }
        DeviceSelection::AutoMesh { backend } => Some(match backend {
            Some(b) => DeviceRequest::Backend(*b),
            None => DeviceRequest::Automatic,
        }),
    }
}

/// Reconcile `device` and `device_selection`, upgrading legacy direct
/// `.device = d` mutations over `Single(Automatic)` into `Single(d)` while
/// rejecting genuinely conflicting explicit pairs.
fn reconcile_device_selection(
    device: DeviceRequest,
    selection: DeviceSelection,
) -> Result<DeviceSelection, String> {
    match selection {
        DeviceSelection::Single(DeviceRequest::Automatic) => Ok(DeviceSelection::Single(device)),
        other => {
            if let Some(expected) = canonical_device_for_selection(&other) {
                if device != expected {
                    return Err(format!(
                        "manifest device `{device}` disagrees with device_selection {other:?}"
                    ));
                }
            }
            Ok(other)
        }
    }
}

impl<'de> serde::Deserialize<'de> for ExecutionManifest {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::{self, IgnoredAny, MapAccess, SeqAccess, Visitor};
        use std::fmt;

        const FIELDS: &[&str] = &[
            "package",
            "definition",
            "model",
            "service",
            "path",
            "device",
            "device_selection",
            "kernel_cache",
            "model_store",
            "release",
            "tuning",
            "tuning_trace",
            "plan_form",
            "memory_limits",
        ];

        enum Field {
            Package,
            Definition,
            Model,
            Service,
            Path,
            Device,
            DeviceSelection,
            KernelCache,
            ModelStore,
            Release,
            Tuning,
            TuningTrace,
            PlanForm,
            MemoryLimits,
            Ignore,
        }

        impl<'de> serde::Deserialize<'de> for Field {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                struct FieldVisitor;
                impl Visitor<'_> for FieldVisitor {
                    type Value = Field;

                    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                        formatter.write_str("field identifier")
                    }

                    fn visit_str<E: de::Error>(self, value: &str) -> Result<Field, E> {
                        Ok(match value {
                            "package" => Field::Package,
                            "definition" => Field::Definition,
                            "model" => Field::Model,
                            "service" => Field::Service,
                            "path" => Field::Path,
                            "device" => Field::Device,
                            "device_selection" => Field::DeviceSelection,
                            "kernel_cache" => Field::KernelCache,
                            "model_store" => Field::ModelStore,
                            "release" => Field::Release,
                            "tuning" => Field::Tuning,
                            "tuning_trace" => Field::TuningTrace,
                            "plan_form" => Field::PlanForm,
                            "memory_limits" => Field::MemoryLimits,
                            _ => Field::Ignore,
                        })
                    }
                }
                deserializer.deserialize_identifier(FieldVisitor)
            }
        }

        struct ExecutionManifestVisitor;

        impl<'de> Visitor<'de> for ExecutionManifestVisitor {
            type Value = ExecutionManifest;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("struct ExecutionManifest")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<ExecutionManifest, A::Error> {
                let package = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(0, &self))?;
                let definition = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(1, &self))?;
                let model = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(2, &self))?;
                let service = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(3, &self))?;
                let path = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(4, &self))?;
                let device = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(5, &self))?;
                let device_selection = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(6, &self))?;
                let kernel_cache = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(7, &self))?;
                let model_store = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(8, &self))?;
                let release = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(9, &self))?;
                let tuning = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(10, &self))?;
                let tuning_trace = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(11, &self))?;
                let plan_form = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(12, &self))?;
                let memory_limits = seq.next_element()?.unwrap_or_default();
                let device_selection = reconcile_device_selection(device, device_selection)
                    .map_err(de::Error::custom)?;
                Ok(ExecutionManifest {
                    package,
                    definition,
                    model,
                    service,
                    path,
                    device,
                    device_selection,
                    kernel_cache,
                    model_store,
                    release,
                    tuning,
                    tuning_trace,
                    plan_form,
                    memory_limits,
                })
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<ExecutionManifest, A::Error> {
                let mut package = None;
                let mut definition = None;
                let mut model = None;
                let mut service = None;
                let mut path = None;
                let mut device = None;
                let mut device_selection = None;
                let mut kernel_cache = None;
                let mut model_store = None;
                let mut release = None;
                let mut tuning = None;
                let mut tuning_trace = None;
                let mut plan_form = None;
                let mut memory_limits = None;

                while let Some(key) = map.next_key()? {
                    match key {
                        Field::Package => {
                            if package.is_some() {
                                return Err(de::Error::duplicate_field("package"));
                            }
                            package = Some(map.next_value()?);
                        }
                        Field::Definition => {
                            if definition.is_some() {
                                return Err(de::Error::duplicate_field("definition"));
                            }
                            definition = Some(map.next_value()?);
                        }
                        Field::Model => {
                            if model.is_some() {
                                return Err(de::Error::duplicate_field("model"));
                            }
                            model = Some(map.next_value()?);
                        }
                        Field::Service => {
                            if service.is_some() {
                                return Err(de::Error::duplicate_field("service"));
                            }
                            service = Some(map.next_value()?);
                        }
                        Field::Path => {
                            if path.is_some() {
                                return Err(de::Error::duplicate_field("path"));
                            }
                            path = Some(map.next_value()?);
                        }
                        Field::Device => {
                            if device.is_some() {
                                return Err(de::Error::duplicate_field("device"));
                            }
                            device = Some(map.next_value()?);
                        }
                        Field::DeviceSelection => {
                            if device_selection.is_some() {
                                return Err(de::Error::duplicate_field("device_selection"));
                            }
                            device_selection = Some(map.next_value()?);
                        }
                        Field::KernelCache => {
                            if kernel_cache.is_some() {
                                return Err(de::Error::duplicate_field("kernel_cache"));
                            }
                            kernel_cache = Some(map.next_value()?);
                        }
                        Field::ModelStore => {
                            if model_store.is_some() {
                                return Err(de::Error::duplicate_field("model_store"));
                            }
                            model_store = Some(map.next_value()?);
                        }
                        Field::Release => {
                            if release.is_some() {
                                return Err(de::Error::duplicate_field("release"));
                            }
                            release = Some(map.next_value()?);
                        }
                        Field::Tuning => {
                            if tuning.is_some() {
                                return Err(de::Error::duplicate_field("tuning"));
                            }
                            tuning = Some(map.next_value()?);
                        }
                        Field::TuningTrace => {
                            if tuning_trace.is_some() {
                                return Err(de::Error::duplicate_field("tuning_trace"));
                            }
                            tuning_trace = Some(map.next_value()?);
                        }
                        Field::PlanForm => {
                            if plan_form.is_some() {
                                return Err(de::Error::duplicate_field("plan_form"));
                            }
                            plan_form = Some(map.next_value()?);
                        }
                        Field::MemoryLimits => {
                            if memory_limits.is_some() {
                                return Err(de::Error::duplicate_field("memory_limits"));
                            }
                            memory_limits = Some(map.next_value()?);
                        }
                        Field::Ignore => {
                            let _: IgnoredAny = map.next_value()?;
                        }
                    }
                }

                let package = package.ok_or_else(|| de::Error::missing_field("package"))?;
                let definition =
                    definition.ok_or_else(|| de::Error::missing_field("definition"))?;
                let model = model.ok_or_else(|| de::Error::missing_field("model"))?;
                let service = service.ok_or_else(|| de::Error::missing_field("service"))?;
                let path = path.ok_or_else(|| de::Error::missing_field("path"))?;
                let device: DeviceRequest =
                    device.ok_or_else(|| de::Error::missing_field("device"))?;
                let device_selection = reconcile_device_selection(
                    device,
                    device_selection.unwrap_or(DeviceSelection::Single(device)),
                )
                .map_err(de::Error::custom)?;
                let kernel_cache = kernel_cache.unwrap_or(None);
                let model_store = model_store.unwrap_or(None);
                let release = release.ok_or_else(|| de::Error::missing_field("release"))?;
                let tuning = tuning.ok_or_else(|| de::Error::missing_field("tuning"))?;
                let tuning_trace = tuning_trace.unwrap_or(None);
                let plan_form = plan_form.unwrap_or(None);
                let memory_limits = memory_limits.unwrap_or_default();

                Ok(ExecutionManifest {
                    package,
                    definition,
                    model,
                    service,
                    path,
                    device,
                    device_selection,
                    kernel_cache,
                    model_store,
                    release,
                    tuning,
                    tuning_trace,
                    plan_form,
                    memory_limits,
                })
            }
        }

        deserializer.deserialize_struct("ExecutionManifest", FIELDS, ExecutionManifestVisitor)
    }
}

/// Device-free readiness evidence returned only after worker construction has
/// committed the complete resource plan and qualified execution pack.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourcePlanSummary {
    pub domain_capacity_bytes: u64,
    /// Planned charges when every selected component is resident, not the
    /// opened device's current Seismic charge.
    pub planned_bytes: u64,
    pub immutable_bytes: u64,
    pub state_bytes: u64,
    pub scratch_bytes: u64,
    pub active_sequences: usize,
    pub in_flight_sequences: usize,
    pub retained_sequences: usize,
    pub retention_entries: usize,
    pub history_rows: usize,
}

impl ResourcePlanSummary {
    pub fn from_plan(plan: &ResourcePlan) -> Result<Self, String> {
        let bytes = plan.bytes();
        let capacity = plan.capacity();
        Ok(Self {
            domain_capacity_bytes: plan.domain_capacity_bytes(),
            planned_bytes: bytes.total()?,
            immutable_bytes: bytes
                .target_weights
                .checked_add(bytes.head_weights)
                .and_then(|total| total.checked_add(bytes.vision_weights))
                .ok_or("immutable resource summary overflow")?,
            state_bytes: bytes
                .history
                .checked_add(bytes.recurrent_banks)
                .ok_or("state resource summary overflow")?,
            scratch_bytes: bytes.scratch,
            active_sequences: capacity.live_requests,
            in_flight_sequences: capacity.live_requests,
            retained_sequences: capacity
                .checkpoints
                .checked_add(capacity.retention_entries)
                .ok_or("retained sequence summary overflow")?,
            retention_entries: capacity.retention_entries,
            history_rows: capacity.history_rows,
        })
    }
}

/// The inputs a model accepts besides text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputModalities {
    /// Images: the definition has a vision component and its family renders
    /// images in the chat template.
    pub image: bool,
}

impl InputModalities {
    pub fn of(family: &dyn ModelFamily, definition: &ModelDefinition) -> Self {
        Self {
            image: definition.vision.is_some() && family.media_placeholder(definition).is_some(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReadyInfo {
    pub package: PackageIdentity,
    /// [`perchcore_chat::TemplateInspection::fingerprint`] of the chat
    /// templates the worker read from its own opened package.
    pub template_fingerprint: String,
    /// The inputs the worker's loaded model accepts, from its own opened
    /// package's family and the definition it executes.
    pub modalities: InputModalities,
    pub model: ResolvedModelPolicy,
    pub service: ServiceLimits,
    pub resources: ResourcePlanSummary,
    pub path: ExecutionPath,
    /// The device the worker resolved and opened (rank 0 for multi-device loads).
    pub device: seismic::ExecutorSelector,
    /// All active execution devices in rank order (`[device]` for single-device loads,
    /// every participating GPU for sharded multi-GPU loads).
    #[serde(default)]
    pub active_devices: Vec<seismic::ExecutorSelector>,
    /// Per-rank weight share percentages (summing to 100) for sharded multi-GPU loads;
    /// empty for single-device loads.
    #[serde(default)]
    pub split_percents: Vec<u8>,
    /// Physical interconnect used across active devices when `active_devices.len() > 1`.
    #[serde(default)]
    pub interconnect: Option<seismic::InterconnectKind>,
    /// When multiple GPUs were available to the load but the placement solver kept it on
    /// one GPU, a short user-facing explanation.
    #[serde(default)]
    pub single_gpu_reason: Option<String>,
    /// The backend of the opened device the native path executes on.
    pub backend: seismic::BackendName,
    /// The memory heap's standing when readiness was published.
    pub census: AllocationCensus,
}

/// The serialized form of [`KvCodec`] (a state value).
#[derive(Serialize, Deserialize)]
#[serde(remote = "KvCodec")]
enum KvCodecEncoding {
    Dense,
    AffineK8V4,
    RotatedK4V4,
}

/// A named KV policy in [`KvCodecEncoding`], or none.
fn optional_kv_codec<S: serde::Serializer>(
    codec: &Option<KvCodec>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    #[derive(Serialize)]
    struct Named(#[serde(with = "KvCodecEncoding")] KvCodec);
    codec.map(Named).serialize(serializer)
}

impl ExecutionManifest {
    /// The model store a load's requests and prices read
    /// ([`Self::model_store`]).
    ///
    /// # Panics
    /// For a manifest no package was opened for, which no load is resolved
    /// from.
    pub fn store(&self) -> &std::path::Path {
        self.model_store.as_deref().expect("a load's manifest is resolved from its opened package")
    }

    pub fn new(
        package: PackageManifest,
        definition: ModelDefinition,
        model: ResolvedModelPolicy,
        service: ServiceLimits,
        path: ExecutionPath,
        device: DeviceRequest,
        kernel_cache: Option<PathBuf>,
        model_store: Option<PathBuf>,
        release: ReleaseRate,
    ) -> Result<Self, String> {
        let definition = model.method.executed(definition);
        definition.validate().map_err(|error| error.to_string())?;
        service.validate()?;
        if package.identity != definition.artifact_identity {
            return Err("package manifest and model definition identities differ".into());
        }
        Ok(Self {
            package,
            definition,
            model,
            service,
            path,
            device,
            device_selection: DeviceSelection::Single(device),
            kernel_cache,
            model_store,
            release,
            tuning: TuningSettings::STANDARD,
            tuning_trace: None,
            plan_form: None,
            memory_limits: seismic::MemoryLimits::default(),
        })
    }

    /// Return a copy of this manifest stamped with configured [`seismic::MemoryLimits`].
    pub fn with_memory_limits(mut self, memory_limits: seismic::MemoryLimits) -> Self {
        self.memory_limits = memory_limits;
        self
    }

    /// Return a copy of this manifest stamped with the decided [`PlanForm`].
    pub fn with_plan_form(mut self, form: perchcore_executor::PlanForm) -> Self {
        self.plan_form = Some(form);
        self
    }

    /// Return a copy of this manifest configured with `selection` (`P >= 1`).
    pub fn with_device_selection(mut self, selection: DeviceSelection) -> Self {
        if let Some(req) = canonical_device_for_selection(&selection) {
            self.device = req;
        }
        self.device_selection = selection;
        self
    }

    /// Single canonical device request resolved from `device_selection` (and
    /// preserving direct legacy `.device` mutations over an `Automatic` base).
    pub fn primary_device_request(&self) -> DeviceRequest {
        match &self.device_selection {
            DeviceSelection::Single(req) => {
                if self.device != *req && *req == DeviceRequest::Automatic {
                    self.device
                } else {
                    *req
                }
            }
            DeviceSelection::Mesh(selectors) => selectors
                .first()
                .copied()
                .map(DeviceRequest::Selector)
                .unwrap_or(self.device),
            DeviceSelection::AutoMesh { backend } => match self.device {
                DeviceRequest::Selector(_) => self.device,
                _ => backend.map_or(DeviceRequest::Automatic, DeviceRequest::Backend),
            },
        }
    }
}

fn resolve_method(
    requested: ModelMethod,
    override_width: Option<u8>,
    definition: &ModelDefinition,
) -> Result<ResolvedMethod, String> {
    let head = definition.head.as_ref();
    let use_draft = match requested {
        ModelMethod::Auto => definition.draft.is_some(),
        ModelMethod::DFlash
        | ModelMethod::DSpark
        | ModelMethod::DFlash2
        | ModelMethod::LiLiCorr => true,
        ModelMethod::Plain | ModelMethod::Mtp => false,
    };
    if use_draft {
        let draft = definition
            .draft
            .as_ref()
            .ok_or("a separate-draft method was requested but the package has no draft")?;
        let variant = draft.method.variant();
        if let Some(requested) = requested.draft_variant() {
            if requested != variant {
                return Err(format!(
                    "{requested} was requested but the package's draft is {variant}"
                ));
            }
        }
        let bound = perchcore_executor::draft_proposals(draft);
        let proposals = match override_width {
            Some(0) => return Err("mtp_proposals must be positive".into()),
            Some(width) if width > bound => {
                return Err(format!(
                    "the draft proposes at most {bound} tokens per round"
                ));
            }
            Some(width) => width,
            // Unless a width is asked for, a separate draft's rounds choose
            // theirs among all its block holds (`ModelPolicy::resolve`).
            None => bound,
        };
        return Ok(ResolvedMethod::DFlash { proposals });
    }
    let use_mtp = match requested {
        // A head this executor does not run leaves the model plain, as
        // assessment reports by rejecting that head as the drafter.
        ModelMethod::Auto => perchcore_executor::head_admitted(definition),
        ModelMethod::Plain
        | ModelMethod::DFlash
        | ModelMethod::DSpark
        | ModelMethod::DFlash2
        | ModelMethod::LiLiCorr => false,
        ModelMethod::Mtp => true,
    };
    if !use_mtp {
        if override_width.is_some() {
            return Err("mtp_proposals requires the MTP method".into());
        }
        return Ok(ResolvedMethod::Plain);
    }
    let history = head
        .ok_or("MTP was requested but the artifact has no draft head")?
        .history;
    let (greedy_proposals, sampled_proposals) = match override_width {
        Some(0) => return Err("mtp_proposals must be positive".into()),
        Some(width) if width > MAX_DRAFT_PROPOSALS => {
            return Err(format!("mtp_proposals exceeds {MAX_DRAFT_PROPOSALS}"));
        }
        Some(width) => (width, width),
        // Unless a width is asked for, a head's rounds choose theirs among
        // all it chains (`ModelPolicy::resolve`).
        None => (MAX_DRAFT_PROPOSALS, MAX_DRAFT_PROPOSALS),
    };
    Ok(ResolvedMethod::Mtp {
        greedy_proposals,
        sampled_proposals,
        history,
    })
}

/// The MTP method driving a head of `history`: a head reading the target's
/// history is never primed and drafts from the anchor and the target feature
/// that selected it.
fn mtp(history: HeadHistory, artifact_identity: &str, proposals: usize) -> Result<Mtp, String> {
    match history {
        HeadHistory::Own => Mtp::new(artifact_identity, proposals),
        HeadHistory::Target => Mtp::reading_target(artifact_identity, proposals),
    }
}
