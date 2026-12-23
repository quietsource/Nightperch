//! Filesystem watches over the model locations, so models appear and disappear without a restart.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf, Prefix};
use std::time::Duration;

use perchcore_service_contracts::models::{
    DrafterChoice, DrafterReference, LocalModelsConfiguration,
};
#[cfg(not(windows))]
use notify::{EventKind, RecursiveMode, Watcher};

use crate::identity::stable_path;
use crate::local_roots::{is_ignored_dir_name_str, is_partial_download};

const CASE_INSENSITIVE_OS: bool = cfg!(any(target_os = "macos", windows));

/// How long a location must be quiet before a change is reconciled.
pub(crate) const WATCH_DEBOUNCE: Duration = Duration::from_millis(1_500);

/// How often every enabled location is checked for becoming readable (after a permission change,
/// say), so it is scanned as soon as it is, without a restart.
pub(crate) const ROOT_RECHECK: Duration = Duration::from_secs(10);

/// How often a location whose watch could not start is rescanned instead.
pub(crate) const UNWATCHED_RESCAN: Duration = Duration::from_secs(60);

/// One watch. `interest` is the configured path it stands for; events under an ancestor watched
/// in place of a missing root count only on the way to that root.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct WatchTarget {
    pub(crate) path: PathBuf,
    pub(crate) recursive: bool,
    pub(crate) interest: PathBuf,
}

/// Every enabled root, recursively (a root that is one file through its folder, which also holds
/// its other shards and its drafters), and the directories of drafters attached by local path. A
/// root that does not exist yet is watched through its nearest existing ancestor, so creating it
/// is noticed.
pub(crate) fn watch_targets(configuration: &LocalModelsConfiguration) -> Vec<WatchTarget> {
    let roots = configuration
        .roots
        .iter()
        .filter(|root| root.enabled)
        .map(|root| existing_target(&root.path, true));
    let files = configuration
        .drafters
        .iter()
        .filter_map(|attachment| match &attachment.drafter {
            DrafterChoice::Reference {
                reference: DrafterReference::Local { path },
            } => path.parent(),
            _ => None,
        })
        .map(|directory| existing_target(directory, false));
    let mut targets = roots.chain(files).flatten().collect::<Vec<_>>();
    targets.sort();
    targets.dedup();
    targets
}

fn existing_target(path: &Path, recursive: bool) -> Option<WatchTarget> {
    let interest = stable_path(path);
    if path.is_dir() {
        return Some(WatchTarget {
            path: path.to_path_buf(),
            recursive,
            interest,
        });
    }
    path.ancestors()
        .skip(1)
        .find(|ancestor| ancestor.is_dir())
        .map(|ancestor| WatchTarget {
            path: ancestor.to_path_buf(),
            recursive: false,
            interest,
        })
}

/// Pure in-memory normalized path components for prefix matching without filesystem syscalls.
/// Strips Windows verbatim prefixes (`\\?\`) so canonicalized roots match OS watcher paths, and
/// optionally folds case on case-insensitive filesystems (macOS/Windows).
#[derive(Debug, Clone, PartialEq, Eq)]
struct NormalizedPath {
    components: Vec<String>,
}

impl NormalizedPath {
    fn from_path(path: &Path, case_insensitive: bool) -> Self {
        let mut components = Vec::new();
        let mut root_len = 0_usize;
        for component in path.components() {
            match component {
                Component::Prefix(prefix) => {
                    let normalized = normalize_prefix(prefix);
                    components.push(if case_insensitive {
                        normalized.to_lowercase()
                    } else {
                        normalized
                    });
                    root_len = components.len();
                }
                Component::RootDir => {
                    components.push(String::from("/"));
                    root_len = components.len();
                }
                Component::CurDir => {}
                Component::ParentDir => {
                    if components.len() > root_len
                        && components.last().is_some_and(|last| last != "..")
                    {
                        components.pop();
                    } else if root_len == 0 {
                        components.push(String::from(".."));
                    }
                }
                Component::Normal(part) => {
                    let text = part.to_string_lossy();
                    components.push(if case_insensitive {
                        text.to_lowercase()
                    } else {
                        text.into_owned()
                    });
                }
            }
        }
        Self { components }
    }

    /// Whether `self` is an ancestor of, equal to, or descendant of `other`.
    fn overlaps(&self, other: &Self) -> bool {
        !self.components.is_empty()
            && !other.components.is_empty()
            && self
                .components
                .iter()
                .zip(other.components.iter())
                .all(|(left, right)| left == right)
    }

    /// Relative components strictly beneath `ancestor` when `self` is a strict descendant of
    /// `ancestor`. Ancestor or equal paths return `None` (so missing-root creation along a
    /// configured dot-prefixed path such as `~/.cache/models` is never filtered out).
    fn relative_components_under(&self, ancestor: &Self) -> Option<&[String]> {
        if self.components.len() > ancestor.components.len()
            && self.components[..ancestor.components.len()] == ancestor.components[..]
        {
            Some(&self.components[ancestor.components.len()..])
        } else {
            None
        }
    }
}

fn normalize_prefix(prefix: std::path::PrefixComponent<'_>) -> String {
    match prefix.kind() {
        Prefix::VerbatimDisk(drive) | Prefix::Disk(drive) => {
            format!("{}:", char::from(drive))
        }
        Prefix::VerbatimUNC(server, share) | Prefix::UNC(server, share) => {
            format!(
                "\\\\{}\\{}",
                server.to_string_lossy(),
                share.to_string_lossy()
            )
        }
        Prefix::Verbatim(rest) => rest.to_string_lossy().into_owned(),
        Prefix::DeviceNS(device) => format!("\\\\.\\{}", device.to_string_lossy()),
    }
}

/// Pre-canonicalized watch rule built once when starting a watcher so the OS callback performs
/// pure in-memory prefix matching with zero filesystem syscalls.
#[derive(Debug, Clone)]
struct WatchScope {
    watch_path: PathBuf,
    scope: NormalizedPath,
    interest: PathBuf,
}

impl WatchScope {
    fn from_target(target: &WatchTarget, case_insensitive: bool) -> Self {
        let watch_path = stable_path(&target.path);
        let canonical_interest = stable_path(&target.interest);
        // For a single-file root (non-directory target), widen the match scope to its watched
        // parent directory so sibling shards and sibling drafters are never dropped, while still
        // reporting the configured root's `interest` for `ScanScope::Roots`.
        let scope_path = if std::fs::metadata(&canonical_interest)
            .is_ok_and(|metadata| !metadata.is_dir())
        {
            watch_path.clone()
        } else {
            canonical_interest
        };
        Self {
            watch_path,
            scope: NormalizedPath::from_path(&scope_path, case_insensitive),
            interest: target.interest.clone(),
        }
    }
}

/// The configured paths a batch of changed filesystem paths concerns: the locations each path
/// happened in, or a missing location it may have created. Ignores partial downloads and events
/// inside hidden or OS volume/system directories beneath a watched scope. Pure in-memory matching
/// (no `canonicalize()` / filesystem syscalls).
fn affected_paths<'a>(
    paths: impl IntoIterator<Item = &'a Path>,
    scopes: &[WatchScope],
    case_insensitive: bool,
) -> BTreeSet<PathBuf> {
    paths
        .into_iter()
        .filter(|path| !is_partial_download(path))
        .flat_map(|path| {
            let normalized = NormalizedPath::from_path(path, case_insensitive);
            scopes
                .iter()
                .filter(move |scope| {
                    normalized.overlaps(&scope.scope)
                        && !normalized
                            .relative_components_under(&scope.scope)
                            .is_some_and(|relative| {
                                relative
                                    .iter()
                                    .any(|part| is_ignored_dir_name_str(part, case_insensitive))
                            })
                })
                .map(|scope| scope.interest.clone())
        })
        .collect()
}

#[cfg(not(windows))]
fn affected(
    event: &notify::Event,
    scopes: &[WatchScope],
    case_insensitive: bool,
) -> BTreeSet<PathBuf> {
    if matches!(event.kind, EventKind::Access(_)) {
        return BTreeSet::new();
    }
    affected_paths(
        event.paths.iter().map(PathBuf::as_path),
        scopes,
        case_insensitive,
    )
}

/// Platform watcher backend.
///
/// On Windows, uses our native IOCP `ReadDirectoryChangesW` implementation (`windows_watch`),
/// which watches any directory or drive root in O(1) without directory traversal, never touches
/// restricted system-directory ACLs, and drains all pending overlapped I/O before teardown.
/// On Unix, uses `notify::RecommendedWatcher` (`FSEvents` on macOS, `inotify` on Linux).
#[cfg(windows)]
type PlatformWatcher = crate::windows_watch::WindowsWatcher;
#[cfg(not(windows))]
type PlatformWatcher = notify::RecommendedWatcher;

/// A set of watches that calls `on_change` with the configured paths a burst of events concerned,
/// once the burst has settled. Dropping it stops watching and reports a burst still settling.
pub(crate) struct RootWatcher {
    targets: Vec<WatchTarget>,
    unwatched: BTreeSet<PathBuf>,
    watch_errors: BTreeMap<PathBuf, String>,
    _watcher: PlatformWatcher,
}

/// Whether a watch failure on `path` with `error` should emit a warning given the previous
/// watcher's recorded errors: warns once when a path enters an error state (or its error changes),
/// stays silent while the error is unchanged, and re-arms once the path becomes watchable again.
fn should_warn_watch_error(
    prior_errors: &BTreeMap<PathBuf, String>,
    path: &Path,
    error: &str,
) -> bool {
    prior_errors.get(path).map(String::as_str) != Some(error)
}

fn record_watch_error(
    prior_errors: &BTreeMap<PathBuf, String>,
    watch_path: &Path,
    interest: &Path,
    error: &dyn std::fmt::Display,
    watch_errors: &mut BTreeMap<PathBuf, String>,
    unwatched: &mut BTreeSet<PathBuf>,
) {
    let message = error.to_string();
    if should_warn_watch_error(prior_errors, watch_path, &message) {
        tracing::warn!(
            path = %watch_path.display(),
            %error,
            "model location is not watched; it is rescanned periodically instead"
        );
    }
    watch_errors.insert(watch_path.to_path_buf(), message);
    unwatched.insert(interest.to_path_buf());
}

impl RootWatcher {
    pub(crate) fn start(
        targets: Vec<WatchTarget>,
        prior_errors: &BTreeMap<PathBuf, String>,
        on_change: impl Fn(BTreeSet<PathBuf>) + Send + 'static,
    ) -> Option<Self> {
        let runtime = tokio::runtime::Handle::try_current().ok()?;
        let (events, received) = tokio::sync::mpsc::unbounded_channel::<BTreeSet<PathBuf>>();
        let scopes = targets
            .iter()
            .map(|target| WatchScope::from_target(target, CASE_INSENSITIVE_OS))
            .collect::<Vec<_>>();
        let watch_paths = scopes
            .iter()
            .map(|scope| scope.watch_path.clone())
            .collect::<Vec<_>>();
        let mut unwatched = BTreeSet::new();
        let mut watch_errors = BTreeMap::new();

        #[cfg(windows)]
        let watcher = {
            let requests = targets
                .iter()
                .zip(&watch_paths)
                .map(|(target, watch_path)| crate::windows_watch::WatchRequest {
                    path: watch_path.clone(),
                    recursive: target.recursive,
                })
                .collect::<Vec<_>>();
            let (watcher, results) =
                crate::windows_watch::WindowsWatcher::start(requests, move |paths| {
                    let affected = affected_paths(
                        paths.iter().map(PathBuf::as_path),
                        &scopes,
                        CASE_INSENSITIVE_OS,
                    );
                    if !affected.is_empty() {
                        let _ = events.send(affected);
                    }
                })
                .inspect_err(|error| {
                    tracing::warn!(%error, "model location watcher could not start");
                })
                .ok()?;
            for ((target, watch_path), result) in
                targets.iter().zip(&watch_paths).zip(results)
            {
                if let Err(error) = result {
                    record_watch_error(
                        prior_errors,
                        watch_path,
                        &target.interest,
                        &error,
                        &mut watch_errors,
                        &mut unwatched,
                    );
                }
            }
            watcher
        };

        #[cfg(not(windows))]
        let watcher = {
            let event_handler = move |event: notify::Result<notify::Event>| {
                if let Ok(event) = event {
                    let affected = affected(&event, &scopes, CASE_INSENSITIVE_OS);
                    if !affected.is_empty() {
                        let _ = events.send(affected);
                    }
                }
            };
            let mut watcher = notify::recommended_watcher(event_handler)
                .inspect_err(|error| {
                    tracing::warn!(%error, "model location watcher could not start");
                })
                .ok()?;
            for (target, watch_path) in targets.iter().zip(&watch_paths) {
                let mode = if target.recursive {
                    RecursiveMode::Recursive
                } else {
                    RecursiveMode::NonRecursive
                };
                if let Err(error) = watcher.watch(watch_path, mode) {
                    record_watch_error(
                        prior_errors,
                        watch_path,
                        &target.interest,
                        &error,
                        &mut watch_errors,
                        &mut unwatched,
                    );
                }
            }
            watcher
        };

        runtime.spawn(debounced(received, on_change));
        Some(Self {
            targets,
            unwatched,
            watch_errors,
            _watcher: watcher,
        })
    }

    pub(crate) fn targets(&self) -> &[WatchTarget] {
        &self.targets
    }

    /// The configured paths whose watch could not start, which are rescanned periodically.
    pub(crate) fn unwatched(&self) -> &BTreeSet<PathBuf> {
        &self.unwatched
    }

    /// Watch errors recorded when this watcher started, keyed by watched path.
    pub(crate) fn watch_errors(&self) -> &BTreeMap<PathBuf, String> {
        &self.watch_errors
    }
}

/// Reports each burst of changes once `WATCH_DEBOUNCE` passes without more. A burst still
/// settling when the watch stops (replaced because a location was added, say, or dropped) is
/// reported then, never lost: the watcher owns the only sender, so stopping it ends the channel.
pub(crate) async fn debounced(
    mut received: tokio::sync::mpsc::UnboundedReceiver<BTreeSet<PathBuf>>,
    on_change: impl Fn(BTreeSet<PathBuf>),
) {
    while let Some(mut affected) = received.recv().await {
        loop {
            match tokio::time::timeout(WATCH_DEBOUNCE, received.recv()).await {
                Ok(Some(more)) => affected.extend(more),
                Ok(None) => {
                    on_change(affected);
                    return;
                }
                Err(_) => break,
            }
        }
        on_change(affected);
    }
}
