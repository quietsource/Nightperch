//! The one host-side resolution path (integration spec §8.5): a model's installed material
//! resolved into the engine's device-free configuration, cached by exact material identity.
//! Loads, host-only operations (counting, template application, properties) and protocol
//! request preparation share it; there is no second tokenizer, template or properties path.

use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, Weak};

use futures_util::future::BoxFuture;

use perchcore_engine::assessment::ModelPackagePaths;
use perchcore_engine::composition::EngineConfiguration;
use perchcore_engine::error::ResolveError;
use perchcore_engine::host::HostArtifacts;
use perchcore_engine::options::{
    ExecutionManifest, ModelMethod, ModelPolicy, PackageOptions, ProjectorSelection, standard_service_limits,
};
use perchcore_executor::ExecutionPath;
use perchcore_executor::platform::ReleaseRate;
use perchcore_service_contracts::InventoryError;
use perchcore_service_contracts::models::{
    InstalledModelPackages as _, ModelBundleInput, ModelPackageId, ModelPackageOperand,
    ModelServingConfiguration, ResolvedServableModelBundle, ServableModelBundle,
    SpeculativeDraftSource, SpeculativeDraftSourceInput,
};
use perchcore_service_models::{
    ManagedModelStore, ServableModelBundleKey, servable_model_bundle_key_for_bundle,
};

use crate::assessment::assessor::engine_material;
use crate::assessment::environment::{ServingDevice, serving_policy};

/// Resolved configurations kept for reuse beyond those still held elsewhere. A resolution holds
/// the model's package metadata, tokenizers and templates, 100 to 250 MB for a 250K-token
/// vocabulary, so only the most recently used one is kept; one still held, such as the resident
/// model's, is found again without being kept here.
const RETAINED_CONFIGURATIONS: usize = 1;

/// What an evaluation service bounds every load by, so that a machine serves a cell it would
/// otherwise hold resident or refuse. The product bounds nothing: its loads are what assessment
/// admits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoadBounds {
    /// The bound on every load's weights (`ModelPolicy::weight_bound`).
    pub weight_bound: Option<perchcore_executor::WeightBound>,
    /// The context every load serves, in place of its model's declared one.
    pub context_tokens: Option<usize>,
    /// Every load decodes plainly, its drafter left out.
    pub plain: bool,
}

/// One model's device-free engine configuration.
pub struct ResolvedConfiguration {
    /// Chat semantics: tokenizer, templates, properties.
    pub host: Arc<HostArtifacts>,
    /// What a worker loads, on exactly the serving device: its preview and its load open that
    /// device or fail.
    pub manifest: ExecutionManifest,
    /// The installed packages the configuration reads.
    pub package_ids: Vec<ModelPackageId>,
}

/// A configuration as one user of it holds it: the shared configuration, and that user's own
/// resolution of the material it reads, which holds the material's files for as long as the user
/// does. The cache keeps configurations only, never a file: a removal of the files waits for no
/// cached configuration.
pub struct HeldConfiguration {
    pub configuration: Arc<ResolvedConfiguration>,
    _material: ResolvedServableModelBundle,
}

impl std::ops::Deref for HeldConfiguration {
    type Target = ResolvedConfiguration;

    fn deref(&self) -> &ResolvedConfiguration {
        &self.configuration
    }
}

/// The shared resolved-configuration cache.
pub struct ResolvedConfigurations {
    models: Arc<ManagedModelStore>,
    kernel_directory: PathBuf,
    release: ReleaseRate,
    serving: ServingDevice,
    bounds: LoadBounds,
    memory_limits: seismic::MemoryLimits,
    cache: ResolutionCache<ResolvedConfiguration>,
}

impl ResolvedConfigurations {
    pub fn new(
        models: Arc<ManagedModelStore>,
        kernel_directory: PathBuf,
        release: ReleaseRate,
        serving: ServingDevice,
        bounds: LoadBounds,
    ) -> Self {
        Self {
            models,
            kernel_directory,
            release,
            serving,
            bounds,
            memory_limits: seismic::MemoryLimits::default(),
            cache: ResolutionCache::new(RETAINED_CONFIGURATIONS),
        }
    }

    /// Attach configured [`seismic::MemoryLimits`] stamped onto every resolved
    /// [`ExecutionManifest`] so workers enforce the exact same limits as assessment.
    pub fn with_memory_limits(mut self, memory_limits: seismic::MemoryLimits) -> Self {
        self.memory_limits = memory_limits;
        self
    }

    /// The kernel cache directory where standing machine measurement records are stored.
    pub fn kernel_directory(&self) -> &std::path::Path {
        &self.kernel_directory
    }

    /// The configuration's resolution at its profile's context, held by the caller, resolving the
    /// configuration once for concurrent callers. A resolution is kept by its bundle, its context and the files its packages are at
    /// now: a package is named by its content, which may be in several places or move, so a file
    /// moved, or the copy that served it gone, resolves afresh from where the package is, never
    /// from where it was.
    pub fn resolve<'a>(
        &'a self,
        configuration: &'a ModelServingConfiguration,
    ) -> BoxFuture<'a, Result<HeldConfiguration, InventoryError>> {
        Box::pin(async move {
            let (input, package_ids) = (installed_bundle(&configuration.bundle), configuration.bundle.package_ids());
            let material = self.models.resolve_bundle(input).await?;
            let paths = engine_material(&material)?;
            let context_tokens = configuration.profile.context_length;
            let key = ResolutionKey {
                bundle: servable_model_bundle_key_for_bundle(&configuration.bundle),
                context_tokens,
                files: paths
                    .target_shards
                    .iter()
                    .cloned()
                    .chain(paths.projector.clone())
                    .chain(paths.draft.clone())
                    .collect(),
            };
            let configuration = self
                .cache
                .resolve(key, || self.resolve_material(paths, package_ids, context_tokens))
                .await?;
            Ok(HeldConfiguration { configuration, _material: material })
        })
    }

    async fn resolve_material(
        &self,
        paths: ModelPackagePaths,
        package_ids: Vec<ModelPackageId>,
        context_tokens: u32,
    ) -> Result<Arc<ResolvedConfiguration>, InventoryError> {
        let device_selection = self.serving.device_selection();
        let configuration = engine_configuration(
            paths,
            self.kernel_directory.clone(),
            self.release,
            &self.serving,
            self.bounds,
            context_tokens,
        );
        let resolved = perchcore_service_utils::blocking::run(move || configuration.resolve())
            .await
            .map_err(resolve_failure)?;
        let manifest = resolved
            .manifest
            .with_device_selection(device_selection)
            .with_memory_limits(self.memory_limits.clone());
        Ok(Arc::new(ResolvedConfiguration {
            host: resolved.host,
            manifest,
            package_ids,
        }))
    }

    /// Evict any cached configurations referencing one of `package_ids` so their
    /// tokenizers and templates are freed immediately when packages are removed.
    pub fn evict_packages(&self, package_ids: &[ModelPackageId]) {
        if package_ids.is_empty() {
            return;
        }
        self.cache.evict_where(|config| {
            config
                .package_ids
                .iter()
                .any(|id| package_ids.contains(id))
        });
    }

    /// Drop retained idle configurations (and their tokenizer/template
    /// [`HostArtifacts`]) that are not held by any active resident engine or
    /// caller, freeing host RSS before loading a model (#685).
    pub fn release_idle(&self) {
        self.cache.release_idle();
    }
}

/// The engine configuration serving a bundle's material: its components, its declared method
/// (a separate draft's method is the bundle's, never `Auto`), the standard service limits, on
/// the serving device, at `served` tokens of context, the profile's (the tier assessment serves
/// it at; 0, a package not read yet, the artifact's), unless the bounds fix every load's.
fn engine_configuration(
    package: ModelPackagePaths,
    kernel_directory: PathBuf,
    release: ReleaseRate,
    serving: &ServingDevice,
    bounds: LoadBounds,
    served: u32,
) -> EngineConfiguration {
    EngineConfiguration {
        package: PackageOptions {
            target_shards: package.target_shards,
            projector: match package.projector {
                Some(projector) => ProjectorSelection::Explicit(projector),
                None => ProjectorSelection::Disabled,
            },
            draft: package.draft.filter(|_| !bounds.plain),
        },
        model: ModelPolicy {
            method: if bounds.plain { ModelMethod::Plain } else { package.method },
            weight_bound: bounds.weight_bound,
            ..serving_policy()
        },
        context_tokens: bounds
            .context_tokens
            .or((served > 0).then_some(served as usize)),
        service: standard_service_limits(),
        path: ExecutionPath::Native,
        device: serving.request(),
        kernel_cache: Some(kernel_directory),
        release,
    }
}

/// The bundle over its installed packages.
fn installed_bundle(bundle: &ServableModelBundle) -> ModelBundleInput {
    let installed = |package_id: &ModelPackageId| ModelPackageOperand::Installed {
        package_id: package_id.clone(),
    };
    match bundle {
        ServableModelBundle::Standalone { package } => ModelBundleInput::Standalone {
            package: installed(&package.id),
        },
        ServableModelBundle::SpeculativeDecoding {
            target,
            draft_source,
            method,
        } => ModelBundleInput::SpeculativeDecoding {
            target: installed(&target.id),
            draft_source: match draft_source {
                SpeculativeDraftSource::Embedded => SpeculativeDraftSourceInput::Embedded,
                SpeculativeDraftSource::Separate { draft } => SpeculativeDraftSourceInput::Separate {
                    draft: installed(&draft.id),
                },
            },
            method: method.clone(),
        },
    }
}

/// A resolution failure as the service reports it.
pub fn resolve_failure(error: ResolveError) -> InventoryError {
    let code = match &error {
        ResolveError::Unsupported(_) => "unsupported_model",
        ResolveError::Artifact(_) => "invalid_model_package",
        ResolveError::InvalidConfiguration { .. } => "invalid_model_configuration",
    };
    InventoryError::ModelOperation {
        code: code.to_owned(),
        message: error.to_string(),
        retryable: false,
    }
}

/// A resolution's identity: the bundle, and the files its material is read from.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ResolutionKey {
    bundle: ServableModelBundleKey,
    context_tokens: u32,
    files: Vec<PathBuf>,
}

type Entry<T> = Arc<tokio::sync::OnceCell<Arc<T>>>;

/// Resolutions by key: the `retained` most recently used, and every one something else still
/// holds, which is found again rather than resolved twice. Concurrent callers for one key share
/// one resolution; a failed resolution is not kept.
struct ResolutionCache<T, K = ResolutionKey> {
    retained: usize,
    recent: Mutex<VecDeque<(K, Entry<T>)>>,
    held: Mutex<BTreeMap<K, Weak<T>>>,
}

impl<T, K: Clone + Ord> ResolutionCache<T, K> {
    fn new(retained: usize) -> Self {
        Self {
            retained,
            recent: Mutex::new(VecDeque::new()),
            held: Mutex::new(BTreeMap::new()),
        }
    }

    async fn resolve<E, F, Fut>(&self, key: K, resolve: F) -> Result<Arc<T>, E>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<Arc<T>, E>>,
    {
        let entry = self.entry(&key);
        let resolved = entry
            .get_or_try_init(|| async {
                match self.still_held(&key) {
                    Some(resolved) => Ok(resolved),
                    None => resolve().await,
                }
            })
            .await
            .cloned();
        match &resolved {
            Ok(resolved) => self.hold(key, resolved),
            Err(_) => self.forget(&key, &entry),
        }
        resolved
    }

    fn entry(&self, key: &K) -> Entry<T> {
        let mut recent = self.recent.lock().expect("resolution cache lock");
        if let Some(position) = recent.iter().position(|(existing, _)| existing == key) {
            let used = recent.remove(position).expect("position is in range");
            let entry = Arc::clone(&used.1);
            recent.push_back(used);
            return entry;
        }
        let entry = Entry::default();
        recent.push_back((key.clone(), Arc::clone(&entry)));
        while recent.len() > self.retained {
            recent.pop_front();
        }
        entry
    }

    fn still_held(&self, key: &K) -> Option<Arc<T>> {
        self.held
            .lock()
            .expect("resolution cache lock")
            .get(key)
            .and_then(Weak::upgrade)
    }

    fn hold(&self, key: K, resolved: &Arc<T>) {
        let mut held = self.held.lock().expect("resolution cache lock");
        held.retain(|_, resolved| resolved.strong_count() > 0);
        held.insert(key, Arc::downgrade(resolved));
    }

    fn forget(&self, key: &K, entry: &Entry<T>) {
        self.recent
            .lock()
            .expect("resolution cache lock")
            .retain(|(existing, existing_entry)| {
                existing != key || !Arc::ptr_eq(existing_entry, entry)
            });
    }

    fn evict_where(&self, mut predicate: impl FnMut(&T) -> bool) {
        {
            let mut recent = self.recent.lock().expect("resolution cache lock");
            recent.retain(|(_, entry)| match entry.get() {
                Some(resolved) => !predicate(resolved),
                None => true,
            });
        }
        {
            let mut held = self.held.lock().expect("resolution cache lock");
            held.retain(|_, weak| match weak.upgrade() {
                Some(resolved) => !predicate(&resolved),
                None => false,
            });
        }
    }

    fn release_idle(&self) {
        {
            let mut recent = self.recent.lock().expect("resolution cache lock");
            recent.retain(|(_, entry)| match entry.get() {
                // Keep resolutions currently held by an active caller (e.g. a
                // resident engine: `strong_count > 1`) or still initializing;
                // drop idle cache-only entries immediately so their
                // `HostArtifacts` RSS returns to the OS.
                Some(resolved) => Arc::strong_count(resolved) > 1,
                None => true,
            });
        }
        {
            let mut held = self.held.lock().expect("resolution cache lock");
            held.retain(|_, weak| weak.strong_count() > 0);
        }
    }

}
