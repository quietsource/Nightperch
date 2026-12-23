use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use perchcore_service_contracts::models::{
    KnownUnsupportedReason, ModelId, ModelPackage, UnsupportedReason,
};
use perchcore_artifacts::catalog_headers::ArtifactHeader;
use perchcore_service_contracts::{
    ComponentRelationship, ComponentRole, ContentIdentity, HuggingFaceCredential,
    HuggingFaceModelCatalog,
    HuggingFaceBaseRelation, HuggingFaceModelBase, HuggingFaceModelSearchRequest,
    HuggingFaceModelSearchResult, HuggingFaceModelSearchResults, HuggingFaceRepositoryCheck,
    HuggingFaceRepositoryCheckRequest, HuggingFaceRepositoryFile, HuggingFaceRepositoryRequest, HuggingFaceRepositorySnapshot,
    Integrity, InventoryEntryId, InventoryError, ModelComponent, ModelLocation, ModelPreviewSource,
    ModelSource, ResolvedComponent, ResolvedModel,
};
use reqwest::header::{CONTENT_RANGE, ETAG, IF_NONE_MATCH, RANGE};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::cache::{ModelCacheWorkspace, ModelIndexKind};
use crate::candidate_files::RecognizedArchitectures;
use crate::catalog::write_header_file;
use crate::developers::DeveloperEvidence;
use crate::hugging_face::{
    HubAccessRefusal, classify_hub_response_refusal, error_chain, hub_forbidden_message,
    is_proxy_auth_reqwest_error, require_requested_revision, revision_metadata_url,
};
use crate::identity::content_id;
use crate::inventory::{ManagedModelStore, build_model, now};
use crate::lineage::CatalogLineage;
use crate::search_shape::{CatalogFingerprints, HeaderVerdicts, RecommendedVersions, RepositoryModel};

const MAX_HUB_METADATA_BYTES: usize = 16 * 1024 * 1024;
const MAX_HUB_SIBLINGS: usize = 100_000;
const MAX_HUB_SEARCH_RESULTS: u32 = 50;
const MAX_HUB_SEARCH_QUERY_BYTES: usize = 200;
const HUB_SEARCH_TTL: Duration = Duration::from_secs(300);
const MAX_HUB_SEARCH_CACHE_ENTRIES: usize = 256;
const MAX_MODEL_COMPONENTS: u32 = 256;
const MAX_COMPONENT_LOGICAL_BYTES: u64 = 1024 * 1024 * 1024 * 1024;
const HUB_REQUEST_ATTEMPTS: usize = 3;
const HUB_RETRY_BASE_DELAY: Duration = Duration::from_millis(250);
/// How long inspecting a result's repository for its recommended version may take before the
/// result is shown without one.
const RECOMMENDATION_TIMEOUT: Duration = Duration::from_secs(30);
/// Repository checks run at once, whoever asks: matches active Explore concurrency (4) so
/// background checks stay responsive without fanning out dozens of concurrent quant pipelines.
const CONCURRENT_CHECKS: usize = 4;
/// Times a check is run again after Hugging Face's rate limit cut it short, each once the limit's
/// pause has passed.
const RATE_LIMITED_CHECK_RETRIES: usize = 2;

/// Live Hub search and immutable resolution for the service's API. Catalog publication and
/// managed inventory do not depend on these queries.
pub struct HuggingFaceDiscovery {
    models: Arc<ManagedModelStore>,
    architectures: RecognizedArchitectures,
    verdicts: Arc<dyn HeaderVerdicts>,
    lineage: Arc<CatalogLineage>,
    catalog: Arc<dyn CatalogFingerprints>,
    recommendations: Arc<dyn RecommendedVersions>,
    searches: tokio::sync::Mutex<BTreeMap<String, (Instant, HuggingFaceModelSearchResults)>>,
    checks: tokio::sync::Semaphore,
}

impl HuggingFaceDiscovery {
    #[must_use]
    pub fn new(
        models: Arc<ManagedModelStore>,
        architectures: RecognizedArchitectures,
        verdicts: Arc<dyn HeaderVerdicts>,
        lineage: Arc<CatalogLineage>,
        catalog: Arc<dyn CatalogFingerprints>,
        recommendations: Arc<dyn RecommendedVersions>,
    ) -> Self {
        Self {
            models,
            architectures,
            verdicts,
            lineage,
            catalog,
            recommendations,
            searches: tokio::sync::Mutex::new(BTreeMap::new()),
            checks: tokio::sync::Semaphore::new(CONCURRENT_CHECKS),
        }
    }

    async fn search_uncached(
        &self,
        query: &str,
        include_catalog: bool,
        request: &HuggingFaceModelSearchRequest,
    ) -> Result<HuggingFaceModelSearchResults, InventoryError> {
        let mut url = reqwest::Url::parse(self.models.client.endpoint())
            .map_err(|error| InventoryError::Internal(error.to_string()))?;
        url.path_segments_mut()
            .map_err(|()| InventoryError::Internal("invalid hub endpoint".to_owned()))?
            .pop_if_empty()
            .push("api")
            .push("models");
        {
            let mut pairs = url.query_pairs_mut();
            if !query.is_empty() {
                pairs.append_pair("search", query);
            }
            pairs
                .append_pair("filter", "gguf")
                .append_pair("sort", if query.is_empty() { "trendingScore" } else { "downloads" })
                .append_pair("direction", "-1")
                .append_pair("limit", &request.limit.to_string());
        }
        if let Some(cursor) = &request.cursor {
            url.query_pairs_mut().append_pair("cursor", cursor);
        }
        for field in [
            "sha",
            "lastModified",
            "downloads",
            "likes",
            "tags",
            "private",
            "gated",
            "gguf",
            "siblings",
            "baseModels",
        ] {
            url.query_pairs_mut().append_pair("expand", field);
        }
        let token = self.models.hub_token();
        let search_started = std::time::Instant::now();
        let response = send_hub_get(&self.models.http, token.as_deref(), url.clone()).await?;
        if response.status() == reqwest::StatusCode::TOO_MANY_REQUESTS {
            return Err(hub_rate_limited(hub_pause(&url).unwrap_or(DEFAULT_RATE_LIMIT_PAUSE)));
        }
        if !response.status().is_success() {
            return Err(InventoryError::Upstream(format!(
                "Hugging Face search returned HTTP {}",
                response.status()
            )));
        }
        let next_cursor = next_page_cursor(response.headers());
        let metadata: Vec<HubSearchModel> = serde_json::from_slice(
            &bounded_response_bytes(response, MAX_HUB_METADATA_BYTES).await?,
        )
        .map_err(|error| InventoryError::Upstream(error.to_string()))?;
        let catalog_repositories = self.lineage.repositories();
        let mut kept = Vec::new();
        for model in metadata {
            // A listing the search itself returned that names no GGUF: nothing in it can be added
            // (the Hub's gguf filter also matches a tag). No listing says nothing.
            if model
                .siblings
                .as_ref()
                .is_some_and(|siblings| !siblings.iter().any(|sibling| valid_gguf_path(Path::new(&sibling.rfilename))))
            {
                continue;
            }
            let Some(mut result) = model.into_contract() else {
                continue;
            };
            // The Hub describes a repository by one GGUF it picks, sometimes its projector: a
            // projector's architecture is never the model's.
            result.architecture = result
                .architecture
                .filter(|architecture| architecture != perchcore_artifacts::gguf::PROJECTOR_ARCHITECTURE);
            // A repository of drafters alone is told by its files' headers when it is checked,
            // never by its Hub tags: a model built with a prediction head is tagged as a drafter.
            if !include_catalog && catalog_repositories.contains(&result.repository.to_lowercase()) {
                continue;
            }
            kept.push(result);
        }
        tracing::debug!(hub_ms = search_started.elapsed().as_millis(), results = kept.len(), "search hub query");
        Ok(HuggingFaceModelSearchResults {
            results: kept,
            next_cursor,
        })
    }

    /// What the listed repository at `request.commit` holds on this machine (see
    /// `HuggingFaceRepositoryCheck`). Its model file's header comes first: its architecture, which
    /// replaces the Hub's and is unsupported when the service doesn't serve it (the engine doesn't
    /// run it, or its family is withheld), the engine's refusal of the header itself (reasons that
    /// hold for every version, never weight types or this machine's), and the first catalog model
    /// whose shape fingerprint it has. Names and declared lineage never decide. A repository whose
    /// headers were read and hold no model file (no architecture, a projector's or a drafter's, or
    /// a layer-split piece) is unreadable; when the read failed or timed out (a gated repository's
    /// refused files among them), the Hub's architecture is all there is to judge. A repository whose files read are all drafters' (a
    /// separate drafter architecture, one the engine doesn't run tagged for speculative decoding,
    /// or a prediction head alone, as an MTP block) or projectors' is not a model: drafters are
    /// offered only in drafter lists. Only a repository the engine may run has its versions
    /// assessed, for the one inspection would recommend.
    async fn check_repository(
        &self,
        request: HuggingFaceRepositoryCheckRequest,
    ) -> HuggingFaceRepositoryCheck {
        let catalog = self.catalog.catalog_fingerprints().await;
        let mut architecture = None;
        let mut variant_of = None;
        let mut base_repositories = Vec::new();
        let mut unsupported = Vec::new();
        match crate::search_shape::repository_model(
            &self.models,
            &self.architectures,
            self.verdicts.as_ref(),
            &catalog,
            &request.repository,
            &request.commit,
            request.restricted,
        )
        .await
        {
            Some(RepositoryModel::Model {
                architecture: read,
                shape,
                base_repositories: bases,
                unsupported: refused,
            }) => {
                variant_of = shape.and_then(|shape| shape.variant_of(&catalog));
                base_repositories = bases;
                unsupported = if self.architectures.serves(&read) {
                    refused
                } else {
                    vec![UnsupportedReason::Known(KnownUnsupportedReason::Architecture {
                        architecture: read.clone(),
                    })]
                };
                architecture = Some(read);
            }
            Some(RepositoryModel::Unreadable) => {
                unsupported = vec![UnsupportedReason::Known(KnownUnsupportedReason::Unreadable)];
            }
            Some(RepositoryModel::Drafter | RepositoryModel::Projector) => {
                return HuggingFaceRepositoryCheck::NotAModel;
            }
            None => {
                if request
                    .architecture
                    .as_deref()
                    .is_some_and(|listed| self.architectures.is_separate_drafter(listed))
                {
                    return HuggingFaceRepositoryCheck::NotAModel;
                }
                if let Some(listed) = request
                    .architecture
                    .clone()
                    .filter(|listed| !self.architectures.admits_repository(Some(listed)))
                {
                    unsupported = vec![UnsupportedReason::Known(KnownUnsupportedReason::Architecture {
                        architecture: listed,
                    })];
                }
            }
        }
        let developer = crate::model_developers().resolve(DeveloperEvidence {
            repository: Some(&request.repository),
            base_repositories: &base_repositories,
            variant_of: variant_of.as_ref(),
            architecture: architecture.as_deref().or(request.architecture.as_deref()),
        });
        let mut recommended = None;
        if unsupported.is_empty() {
            match self.recommended_version(&request).await {
                crate::search_shape::SearchRecommendation::Version(version) => {
                    recommended = Some(version);
                }
                crate::search_shape::SearchRecommendation::Unsupported(reasons) => {
                    unsupported = reasons;
                }
                crate::search_shape::SearchRecommendation::Unknown => {}
            }
        }
        HuggingFaceRepositoryCheck::Model {
            architecture,
            variant_of: unsupported.is_empty().then_some(variant_of).flatten(),
            developer,
            base: base_repositories.first().map(|repository| HuggingFaceModelBase {
                repository: repository.clone(),
                relation: HuggingFaceBaseRelation::Unknown,
            }),
            unsupported,
            recommended,
        }
    }

    /// The version inspection would recommend for `request`'s repository at its commit; unknown
    /// when its versions can't be assessed within [`RECOMMENDATION_TIMEOUT`].
    async fn recommended_version(
        &self,
        request: &HuggingFaceRepositoryCheckRequest,
    ) -> crate::search_shape::SearchRecommendation {
        let inspect = self.recommendations.recommended_version(
            request.repository.clone(),
            request.commit.clone(),
            request.background,
        );
        tokio::time::timeout(RECOMMENDATION_TIMEOUT, inspect)
            .await
            .map_err(|_| {
                tracing::debug!(repository = %request.repository, "search recommendation timed out");
            })
            .unwrap_or(crate::search_shape::SearchRecommendation::Unknown)
    }
}

/// The Hub's cursor for the page after this one, from the `Link: <…cursor=…>; rel="next"` header.
fn next_page_cursor(headers: &reqwest::header::HeaderMap) -> Option<String> {
    headers
        .get_all(reqwest::header::LINK)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .find(|link| link.contains("rel=\"next\""))
        .and_then(|link| {
            let target = link.trim().strip_prefix('<')?.split_once('>')?.0;
            reqwest::Url::parse(target).ok()?.query_pairs().find(|(key, _)| key == "cursor").map(|(_, value)| value.into_owned())
        })
}

/// The repository a pasted Hugging Face reference names, read the way a model is added: a link
/// (`https://huggingface.co/owner/repo/…`, `hf.co/owner/repo`), or `owner/repo` naming a version
/// (`:QUANT`, `:path.gguf`), a revision (`@revision`) or a file (`/path.gguf`), with or without
/// `hf:`. Anything else, `owner/repo` alone among it, is searched as typed.
fn pasted_repository(query: &str) -> Option<String> {
    let query = query.trim();
    if let Some(repository) = crate::candidate_files::hugging_face_repository_from_url(query) {
        return Some(repository);
    }
    let (prefixed, reference) = match query.strip_prefix("hf:") {
        Some(reference) => (true, reference),
        None => (false, query),
    };
    let (head, version) = match reference.split_once(':') {
        Some((head, version)) => (head, Some(version)),
        None => (reference, None),
    };
    let (head, revision) = match head.split_once('@') {
        Some((head, revision)) => (head, Some(revision)),
        None => (head, None),
    };
    let mut parts = head.splitn(3, '/');
    let owner = parts.next()?;
    let name = parts.next()?;
    let file = parts.next();
    let qualified = prefixed
        || version.is_some_and(|version| !version.is_empty())
        || revision.is_some_and(valid_hub_revision)
        || file.is_some_and(|file| file.to_ascii_lowercase().ends_with(".gguf"));
    (qualified && valid_repository_part(owner) && valid_repository_part(name))
        .then(|| format!("{owner}/{name}"))
}

impl HuggingFaceModelCatalog for HuggingFaceDiscovery {
    fn search(
        &self,
        request: HuggingFaceModelSearchRequest,
    ) -> BoxFuture<'_, Result<HuggingFaceModelSearchResults, InventoryError>> {
        Box::pin(async move {
            let repository = pasted_repository(&request.query);
            let query = repository.as_deref().unwrap_or(request.query.trim());
            let include_catalog = repository.is_some()
                || query
                    .split_once('/')
                    .is_some_and(|(owner, name)| !name.contains('/') && valid_repository_part(owner) && valid_repository_part(name));
            if query.len() > MAX_HUB_SEARCH_QUERY_BYTES
                || request.limit == 0
                || request.limit > MAX_HUB_SEARCH_RESULTS
            {
                return Err(InventoryError::InvalidRequest(format!(
                    "Hugging Face search requires a query of at most {MAX_HUB_SEARCH_QUERY_BYTES} bytes and a limit between 1 and {MAX_HUB_SEARCH_RESULTS}"
                )));
            }
            let cache_key = format!(
                "{}:{}:{}:{}",
                query.to_lowercase(),
                include_catalog,
                request.limit,
                request.cursor.as_deref().unwrap_or_default()
            );
            {
                let mut searches = self.searches.lock().await;
                searches.retain(|_, (captured, _)| captured.elapsed() <= HUB_SEARCH_TTL);
                if let Some((_, result)) = searches.get(&cache_key) {
                    return Ok(result.clone());
                }
            }
            let result = self.search_uncached(query, include_catalog, &request).await?;
            let mut searches = self.searches.lock().await;
            searches.insert(cache_key, (Instant::now(), result.clone()));
            if searches.len() > MAX_HUB_SEARCH_CACHE_ENTRIES
                && let Some(oldest) = searches
                    .iter()
                    .min_by_key(|(_, (captured, _))| *captured)
                    .map(|(key, _)| key.clone())
            {
                searches.remove(&oldest);
            }
            Ok(result)
        })
    }

    fn check(
        &self,
        request: HuggingFaceRepositoryCheckRequest,
    ) -> BoxFuture<'_, Result<HuggingFaceRepositoryCheck, InventoryError>> {
        Box::pin(async move {
            if request.repository.is_empty() || !valid_hub_revision(&request.commit) {
                return Err(InventoryError::InvalidRequest(
                    "a repository check requires a repository and a commit".to_owned(),
                ));
            }
            let _turn = self.checks.acquire().await.map_err(|error| InventoryError::Internal(error.to_string()))?;
            let endpoint = reqwest::Url::parse(self.models.client.endpoint())
                .map_err(|error| InventoryError::Internal(error.to_string()))?;
            let mut retries = 0;
            loop {
                if let Some(pause) = hub_pause(&endpoint) {
                    tokio::time::sleep(pause).await;
                }
                let check = self.check_repository(request.clone()).await;
                if check.is_complete() || retries == RATE_LIMITED_CHECK_RETRIES || hub_pause(&endpoint).is_none() {
                    return Ok(check);
                }
                retries += 1;
            }
        })
    }

    fn resolve(
        &self,
        request: HuggingFaceRepositoryRequest,
    ) -> BoxFuture<'_, Result<HuggingFaceRepositorySnapshot, InventoryError>> {
        Box::pin(refresh_hugging_face_repository(&self.models, request))
    }

    fn configure_credential(
        &self,
        credential: HuggingFaceCredential,
    ) -> BoxFuture<'_, Result<(), InventoryError>> {
        Box::pin(async move {
            self.models.configure_hub_credential(credential.token)?;
            // Search rows hold what this credential could read; the next search reads again.
            self.searches.lock().await.clear();
            Ok(())
        })
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct CachedHuggingFaceRepositorySnapshot {
    captured_at: u64,
    #[serde(default)]
    etag: Option<String>,
    snapshot: HuggingFaceRepositorySnapshot,
}

pub async fn refresh_hugging_face_repository(
    models: &Arc<ManagedModelStore>,
    request: HuggingFaceRepositoryRequest,
) -> Result<HuggingFaceRepositorySnapshot, InventoryError> {
    validate_repository_request(&request)?;
    let cache_key = repository_cache_key(models.client.endpoint(), &request);
    let cached = models
        .cache
        .read_index::<CachedHuggingFaceRepositorySnapshot>(
            ModelIndexKind::HuggingFaceRepositorySnapshot,
            &cache_key,
        );
    refresh_hub_repository_snapshot(
        models,
        &models.http,
        models.client.endpoint(),
        request,
        cache_key,
        cached,
    )
    .await
}

fn validate_repository_request(
    request: &HuggingFaceRepositoryRequest,
) -> Result<(), InventoryError> {
    if !valid_repository(&request.repository) {
        return Err(InventoryError::InvalidRequest(
            "Hugging Face repository must use owner/repository form".to_owned(),
        ));
    }
    if !valid_hub_revision(&request.revision) {
        return Err(InventoryError::InvalidRequest(
            "Hugging Face revision contains unsupported characters".to_owned(),
        ));
    }
    Ok(())
}

fn repository_cache_key(endpoint: &str, request: &HuggingFaceRepositoryRequest) -> String {
    format!("{endpoint}:{}@{}", request.repository, request.revision)
}

pub struct PreparedPreview {
    pub model: ResolvedModel,
    pub repository: String,
    pub commit: String,
    pub components: Vec<ModelComponent>,
    pub headers: Vec<PreparedPreviewHeader>,
    pub artifact_fingerprint: String,
    _workspace: ModelCacheWorkspace,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedPreviewHeader {
    pub path: PathBuf,
    pub digest: String,
}

/// One remote GGUF component's virtual header metadata, backed directly by the content-addressed
/// header cache without materializing temporary files in `.work`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VirtualPreviewHeader {
    pub path: PathBuf,
    pub size_bytes: u64,
    pub digest: String,
}

/// Header-cache-backed assessment material for a Hugging Face repository snapshot selection,
/// requiring zero temporary `.work` files or sparse file writes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VirtualPreviewHeaders {
    pub repository: String,
    pub commit: String,
    pub target_shards: Vec<VirtualPreviewHeader>,
    pub projector: Option<VirtualPreviewHeader>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct CachedArtifact {
    repository: String,
    commit: String,
    primary_gguf: PathBuf,
    components: Vec<CachedComponent>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct CachedComponent {
    component: ModelComponent,
    header_digest: String,
    #[serde(skip)]
    acquired_header: Option<Vec<u8>>,
}

#[derive(Debug, Deserialize)]
struct HubModel {
    #[serde(default)]
    id: Option<String>,
    sha: Option<String>,
    #[serde(default, rename = "lastModified")]
    last_modified: Option<String>,
    #[serde(default)]
    downloads: Option<u64>,
    #[serde(default)]
    likes: Option<u64>,
    #[serde(default)]
    gated: Option<serde_json::Value>,
    #[serde(default)]
    private: Option<bool>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default, rename = "cardData")]
    card_data: Option<serde_json::Value>,
    #[serde(default)]
    siblings: Vec<HubSibling>,
}

#[derive(Debug, Deserialize)]
struct HubSearchModel {
    id: String,
    sha: Option<String>,
    #[serde(default, rename = "lastModified")]
    last_modified: Option<String>,
    #[serde(default)]
    downloads: Option<u64>,
    #[serde(default)]
    likes: Option<u64>,
    #[serde(default)]
    gated: Option<serde_json::Value>,
    #[serde(default)]
    private: Option<bool>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    gguf: Option<serde_json::Value>,
    #[serde(default)]
    siblings: Option<Vec<HubSearchSibling>>,
    #[serde(default, rename = "baseModels")]
    base_models: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct HubSearchSibling {
    rfilename: String,
}

impl HubSearchModel {
    fn into_contract(self) -> Option<HuggingFaceModelSearchResult> {
        let architecture = self
            .gguf
            .as_ref()
            .and_then(|gguf| gguf.get("architecture"))
            .and_then(serde_json::Value::as_str)
            .map(ToOwned::to_owned);
        let version_count = self.siblings.as_ref().and_then(|siblings| {
            crate::search_shape::version_count(
                siblings
                    .iter()
                    .map(|sibling| Path::new(&sibling.rfilename))
                    .filter(|path| valid_gguf_path(path)),
            )
        });
        let base = self
            .base_models
            .as_ref()
            .and_then(crate::lineage::hub_base_model);
        let base_repositories = base
            .as_ref()
            .map(|entry| entry.repository.clone())
            .into_iter()
            .collect::<Vec<_>>();
        let developer = crate::model_developers().resolve(DeveloperEvidence {
            repository: Some(&self.id),
            base_repositories: &base_repositories,
            architecture: architecture.as_deref(),
            ..DeveloperEvidence::default()
        });
        Some(HuggingFaceModelSearchResult {
            repository: self.id,
            commit: immutable_commit(self.sha?)?,
            last_modified: self.last_modified,
            downloads: self.downloads,
            likes: self.likes,
            gated: hub_gated(self.gated.as_ref()),
            private: self.private.unwrap_or(false),
            tags: self.tags,
            architecture,
            developer,
            version_count,
            base,
        })
    }
}

impl HubModel {
    fn into_snapshot(
        self,
        requested_repository: String,
        requested_revision: &str,
    ) -> Result<HuggingFaceRepositorySnapshot, InventoryError> {
        if self.siblings.len() > MAX_HUB_SIBLINGS {
            return Err(InventoryError::Integrity(
                "Hugging Face metadata contains too many files".to_owned(),
            ));
        }
        let commit = self.sha.and_then(immutable_commit).ok_or_else(|| {
            InventoryError::Integrity(
                "Hugging Face repository did not resolve to an immutable commit".to_owned(),
            )
        })?;
        validate_snapshot_revision(requested_revision, &commit)
            .map_err(InventoryError::Integrity)?;
        let mut gguf_files = self
            .siblings
            .iter()
            .filter(|sibling| valid_gguf_path(Path::new(&sibling.rfilename)))
            .map(|sibling| {
                let (size_bytes, content) = sibling_identity(sibling)?;
                Ok(HuggingFaceRepositoryFile {
                    path: PathBuf::from(&sibling.rfilename),
                    size_bytes,
                    content,
                })
            })
            .collect::<Result<Vec<_>, InventoryError>>()?;
        gguf_files.sort_by(|left, right| left.path.cmp(&right.path));
        if gguf_files.is_empty() {
            return Err(hub_repository_without_gguf());
        }
        let card = self.card_data.as_ref();
        let license = card
            .and_then(|value| value.get("license"))
            .and_then(serde_json::Value::as_str)
            .map(ToOwned::to_owned)
            .or_else(|| tag_value(&self.tags, "license:"));
        let license_url = card
            .and_then(|value| value.get("license_link"))
            .and_then(serde_json::Value::as_str)
            .map(ToOwned::to_owned);
        let mut base_models = card
            .and_then(|value| value.get("base_model"))
            .map(json_strings)
            .unwrap_or_default();
        if base_models.is_empty() {
            base_models = self
                .tags
                .iter()
                .filter_map(|tag| {
                    tag.strip_prefix("base_model:quantized:")
                        .or_else(|| tag.strip_prefix("base_model:"))
                        .map(ToOwned::to_owned)
                })
                .collect();
        }
        base_models.sort();
        base_models.dedup();
        Ok(HuggingFaceRepositorySnapshot {
            repository: self.id.unwrap_or(requested_repository),
            commit,
            last_modified: self.last_modified,
            downloads: self.downloads,
            likes: self.likes,
            gated: hub_gated(self.gated.as_ref()),
            private: self.private.unwrap_or(false),
            license,
            license_url,
            base_models,
            tags: self.tags,
            gguf_files,
        })
    }
}

#[derive(Debug, Deserialize)]
struct HubSibling {
    rfilename: String,
    size: Option<u64>,
    #[serde(rename = "blobId")]
    blob_id: Option<String>,
    lfs: Option<HubLfs>,
}

#[derive(Debug, Deserialize)]
struct HubLfs {
    sha256: String,
    size: u64,
}

enum HubModelFetch {
    NotModified,
    Modified {
        model: HubModel,
        etag: Option<String>,
    },
}

async fn refresh_hub_repository_snapshot(
    models: &ManagedModelStore,
    http: &reqwest::Client,
    endpoint: &str,
    request: HuggingFaceRepositoryRequest,
    cache_key: String,
    cached: Option<CachedHuggingFaceRepositorySnapshot>,
) -> Result<HuggingFaceRepositorySnapshot, InventoryError> {
    let fetched = fetch_hub_model(
        http,
        models.hub_token().as_deref(),
        endpoint,
        &request.repository,
        request.revision.as_str(),
        cached.as_ref().and_then(|cached| cached.etag.as_deref()),
    )
    .await?;
    let (snapshot, etag) = match fetched {
        HubModelFetch::NotModified => {
            let cached = cached.ok_or_else(|| {
                InventoryError::Upstream(
                    "Hugging Face returned not modified without cached metadata".to_owned(),
                )
            })?;
            (cached.snapshot, cached.etag)
        }
        HubModelFetch::Modified { model, etag } => (
            model.into_snapshot(request.repository, request.revision.as_str())?,
            etag,
        ),
    };
    models.cache.write_index(
        ModelIndexKind::HuggingFaceRepositorySnapshot,
        &cache_key,
        &CachedHuggingFaceRepositorySnapshot {
            captured_at: now(),
            etag,
            snapshot: snapshot.clone(),
        },
    );
    Ok(snapshot)
}

async fn fetch_hub_model(
    http: &reqwest::Client,
    token: Option<&str>,
    endpoint: &str,
    repository: &str,
    revision: &str,
    etag: Option<&str>,
) -> Result<HubModelFetch, InventoryError> {
    let url =
        revision_metadata_url(endpoint, repository, revision).map_err(InventoryError::Internal)?;
    let (response, credentialed) = send_with_credential_fallback(token, || {
        let request = http.get(url.clone()).query(&[("blobs", "true")]);
        match etag {
            Some(etag) => request.header(IF_NONE_MATCH, etag),
            None => request,
        }
    })
    .await?;
    if response.status() == reqwest::StatusCode::NOT_MODIFIED {
        return Ok(HubModelFetch::NotModified);
    }
    if matches!(
        response.status(),
        reqwest::StatusCode::UNAUTHORIZED | reqwest::StatusCode::NOT_FOUND
    ) {
        return Err(hub_repository_not_found());
    }
    if let Some(refusal) = classify_hub_response_refusal(&response, credentialed) {
        return Err(hub_refusal_error(refusal));
    }
    if !response.status().is_success() {
        return Err(InventoryError::Upstream(format!(
            "Hugging Face metadata returned HTTP {}",
            response.status()
        )));
    }
    let etag = response
        .headers()
        .get(ETAG)
        .and_then(|value| value.to_str().ok())
        .map(ToOwned::to_owned);
    let model =
        serde_json::from_slice(&bounded_response_bytes(response, MAX_HUB_METADATA_BYTES).await?)
            .map_err(|error| InventoryError::Upstream(error.to_string()))?;
    Ok(HubModelFetch::Modified { model, etag })
}

fn retryable_hub_status(status: reqwest::StatusCode) -> bool {
    status.is_server_error()
}

/// The longest pause a Hub `Retry-After` imposes, and the pause when it names none.
const MAX_RATE_LIMIT_PAUSE: Duration = Duration::from_secs(60);
const DEFAULT_RATE_LIMIT_PAUSE: Duration = Duration::from_secs(30);

/// Until when each host (`host:port`) asked this process to stop sending requests (HTTP 429). A
/// host's rate limit covers every request to it, so no request goes out until it passes.
static HUB_PAUSES: std::sync::LazyLock<std::sync::Mutex<BTreeMap<String, Instant>>> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new(BTreeMap::new()));

fn host_key(url: &reqwest::Url) -> String {
    format!(
        "{}:{}",
        url.host_str().unwrap_or_default(),
        url.port_or_known_default().unwrap_or_default()
    )
}

/// How long `url`'s host has asked this process to wait, if it has.
pub(crate) fn hub_pause(url: &reqwest::Url) -> Option<Duration> {
    let pauses = HUB_PAUSES.lock().ok()?;
    pauses
        .get(&host_key(url))
        .and_then(|until| until.checked_duration_since(Instant::now()))
        .filter(|left| !left.is_zero())
}

fn note_rate_limit(url: &reqwest::Url, response: &reqwest::Response) {
    let pause = response
        .headers()
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.trim().parse::<u64>().ok())
        .map_or(DEFAULT_RATE_LIMIT_PAUSE, Duration::from_secs)
        .min(MAX_RATE_LIMIT_PAUSE);
    if let Ok(mut pauses) = HUB_PAUSES.lock() {
        pauses.insert(host_key(url), Instant::now() + pause);
    }
}

pub(crate) fn hub_rate_limited(left: Duration) -> InventoryError {
    InventoryError::ModelOperation {
        code: "hugging_face_rate_limited".to_owned(),
        message: format!(
            "Hugging Face is limiting requests from this computer. Try again in {} seconds, or sign in to Hugging Face for a higher limit.",
            left.as_secs().max(1)
        ),
        retryable: true,
    }
}

pub(crate) fn hub_proxy_auth_required() -> InventoryError {
    InventoryError::ModelOperation {
        code: "proxy_authentication_required".to_owned(),
        message: "Proxy authentication required. Check your system proxy credentials or HTTP_PROXY / HTTPS_PROXY settings, then try again.".to_owned(),
        retryable: false,
    }
}

/// One Hub request, retried on server failures. A rate limit (HTTP 429) is never retried: it
/// pauses every request to that host for its `Retry-After` (at most a minute), and a request
/// during a pause fails at once without being sent. Proxy authentication failures (HTTP 407) also
/// fail immediately without retrying.
pub(crate) async fn send_hub_request(
    mut request: impl FnMut() -> reqwest::RequestBuilder,
) -> Result<reqwest::Response, InventoryError> {
    let mut last_failure = None;
    for attempt in 0..HUB_REQUEST_ATTEMPTS {
        let (client, built) = request().build_split();
        let built = built.map_err(|error| InventoryError::Internal(error.to_string()))?;
        let url = built.url().clone();
        if let Some(left) = hub_pause(&url) {
            return Err(hub_rate_limited(left));
        }
        match client.execute(built).await {
            Ok(response) if response.status() == reqwest::StatusCode::TOO_MANY_REQUESTS => {
                note_rate_limit(&url, &response);
                return Ok(response);
            }
            Ok(response)
                if response.status() == reqwest::StatusCode::PROXY_AUTHENTICATION_REQUIRED =>
            {
                return Err(hub_proxy_auth_required());
            }
            Ok(response)
                if retryable_hub_status(response.status())
                    && attempt + 1 < HUB_REQUEST_ATTEMPTS =>
            {
                last_failure = Some(format!("HTTP {}", response.status()));
            }
            Ok(response) => return Ok(response),
            Err(error) if is_proxy_auth_reqwest_error(&error) => {
                return Err(hub_proxy_auth_required());
            }
            Err(error) if attempt + 1 < HUB_REQUEST_ATTEMPTS => {
                last_failure = Some(error_chain(&error));
            }
            Err(error) => return Err(InventoryError::Upstream(error_chain(&error))),
        }
        let multiplier = u32::try_from(attempt + 1).unwrap_or(u32::MAX);
        tokio::time::sleep(HUB_RETRY_BASE_DELAY.saturating_mul(multiplier)).await;
    }
    Err(InventoryError::Upstream(last_failure.unwrap_or_else(
        || "Hugging Face request failed".to_owned(),
    )))
}

fn immutable_commit(value: String) -> Option<String> {
    ((40..=64).contains(&value.len())
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)))
    .then_some(value)
}

fn validate_snapshot_revision(requested: &str, commit: &str) -> Result<(), String> {
    if immutable_commit(requested.to_owned()).is_some() {
        require_requested_revision(requested, Some(commit))?;
    }
    Ok(())
}

fn hub_gated(value: Option<&serde_json::Value>) -> bool {
    value.is_some_and(|value| {
        !matches!(
            value,
            serde_json::Value::Bool(false) | serde_json::Value::Null
        )
    })
}

fn tag_value(tags: &[String], prefix: &str) -> Option<String> {
    tags.iter()
        .find_map(|tag| tag.strip_prefix(prefix).map(ToOwned::to_owned))
}

fn json_strings(value: &serde_json::Value) -> Vec<String> {
    match value {
        serde_json::Value::String(value) => vec![value.clone()],
        serde_json::Value::Array(values) => values
            .iter()
            .filter_map(serde_json::Value::as_str)
            .map(ToOwned::to_owned)
            .collect(),
        _ => Vec::new(),
    }
}

struct SelectedComponent<'a> {
    sibling: &'a HubSibling,
    role: ComponentRole,
    shard_index: Option<u32>,
    relationship: Option<ComponentRelationship>,
}

impl ManagedModelStore {
    fn cached_preview_artifact(&self, source: &ModelPreviewSource) -> Option<CachedArtifact> {
        let evidence = serde_json::to_string(source).ok()?;
        self.cache
            .read_index::<CachedArtifact>(ModelIndexKind::Artifact, &evidence)
            .filter(|artifact| artifact_matches_source(artifact, source))
    }

    pub async fn prepare_preview(
        &self,
        source: &ModelPreviewSource,
    ) -> Result<PreparedPreview, InventoryError> {
        let artifact = self.preview_artifact(source).await?;
        self.materialize_preview(artifact)
    }

    /// Resolve the explicit ordered shard paths for `primary` inside `snapshot` using GGUF split
    /// header metadata (`split.no`, `split.count`, `split.tensors.count`) as the single authority.
    pub async fn resolve_snapshot_shards(
        &self,
        snapshot: &HuggingFaceRepositorySnapshot,
        primary: &Path,
    ) -> Result<Vec<PathBuf>, InventoryError> {
        Box::pin(self.resolve_snapshot_shards_with_shared(snapshot, primary, &[])).await
    }

    /// Resolve the explicit ordered shard paths for `primary` inside `snapshot`, using any
    /// explicitly declared `shared_shards` to disambiguate shared split slots (for example an
    /// n-gram table published in multiple precisions).
    pub async fn resolve_snapshot_shards_with_shared(
        &self,
        snapshot: &HuggingFaceRepositorySnapshot,
        primary: &Path,
        shared_shards: &[PathBuf],
    ) -> Result<Vec<PathBuf>, InventoryError> {
        let mut declared = Vec::with_capacity(shared_shards.len());
        for path in shared_shards {
            let Some(file) = snapshot.gguf_files.iter().find(|file| file.path == *path) else {
                return Err(InventoryError::Integrity(format!(
                    "declared shared shard {} does not exist in {}",
                    path.display(),
                    snapshot.repository
                )));
            };
            declared.push(crate::candidate_files::CandidateGguf {
                path: file.path.clone(),
                size_bytes: file.size_bytes,
            });
        }
        let files = snapshot
            .gguf_files
            .iter()
            .map(|file| crate::candidate_files::CandidateGguf {
                path: file.path.clone(),
                size_bytes: file.size_bytes,
            })
            .collect::<Vec<_>>();
        let partitioned = crate::candidate_files::partition_ggufs(&files);
        if let Some(group) = partitioned
            .complete_splits
            .iter()
            .find(|group| group.primary().path == primary)
        {
            if !declared.is_empty() {
                return Err(InventoryError::Integrity(format!(
                    "preview GGUF {} already has a complete split set in {}, so declared shared shards are unused",
                    primary.display(),
                    snapshot.repository
                )));
            }
            return Ok(group.files.iter().map(|file| file.path.clone()).collect());
        }
        if partitioned.unstemmed.iter().any(|file| file.path == primary) {
            if !declared.is_empty() {
                return Err(InventoryError::Integrity(format!(
                    "preview GGUF {} is not a split GGUF in {}, so declared shared shards are unused",
                    primary.display(),
                    snapshot.repository
                )));
            }
            return Ok(vec![primary.to_path_buf()]);
        }
        Box::pin(self.complete_snapshot_shards(snapshot, primary, partitioned, declared)).await
    }

    async fn complete_snapshot_shards(
        &self,
        snapshot: &HuggingFaceRepositorySnapshot,
        primary: &Path,
        partitioned: crate::candidate_files::PartitionedGgufs,
        declared: Vec<crate::candidate_files::CandidateGguf>,
    ) -> Result<Vec<PathBuf>, InventoryError> {
        let Some(incomplete) = partitioned
            .incomplete_splits
            .iter()
            .find(|set| set.present.get(&1).is_some_and(|file| file.path == primary))
        else {
            return Err(InventoryError::Integrity(format!(
                "preview GGUF {} does not exist in the repository snapshot",
                primary.display()
            )));
        };
        let missing_slots = (incomplete.total as usize).saturating_sub(incomplete.present.len());
        let mut to_inspect = std::collections::BTreeSet::new();
        if let Some(probe) = incomplete.probe_shard() {
            to_inspect.insert(probe.path.clone());
        }
        for file in &declared {
            to_inspect.insert(file.path.clone());
        }
        if declared.len() < missing_slots {
            for file in &partitioned.unstemmed {
                to_inspect.insert(file.path.clone());
            }
        }
        let fetched = futures_util::stream::iter(to_inspect)
            .map(|path| async move {
                let Some(file) = snapshot.gguf_files.iter().find(|file| file.path == path) else {
                    return Ok::<_, InventoryError>((path, None));
                };
                let header = self
                    .hugging_face_gguf_header(&snapshot.repository, &snapshot.commit, file, &[])
                    .await?;
                let split = crate::gguf::known_tensors(perchcore_artifacts::gguf::read_header(
                    header.bytes,
                ))
                .ok()
                .and_then(|directory| crate::candidate_files::SplitMetadata::of(&directory));
                Ok((path, split))
            })
            .buffer_unordered(6)
            .collect::<Vec<_>>()
            .await;
        let mut headers = std::collections::BTreeMap::new();
        for item in fetched {
            let (path, split) = item?;
            headers.insert(path, split);
        }
        let stray_later_shards = partitioned
            .unstemmed
            .iter()
            .filter_map(|file| {
                let meta = headers.get(&file.path).copied().flatten()?;
                (meta.index > 0).then(|| (file.clone(), meta))
            })
            .collect::<Vec<_>>();
        crate::candidate_files::complete_split_with_declared(
            incomplete,
            &declared,
            &stray_later_shards,
            &headers,
        )
        .map(|group| group.files.into_iter().map(|file| file.path).collect())
        .map_err(|detail| {
            InventoryError::Integrity(format!(
                "preview GGUF {} in {}: {detail}",
                primary.display(),
                snapshot.repository
            ))
        })
    }

    /// Write `artifact`'s exact header, every shard's of a split GGUF, each extended sparsely
    /// to its file's size, under `root` at `<repository>/<revision>/<path>`, read as a preview
    /// of its pinned source reads it (from the derived cache when it holds it).
    pub async fn export_artifact_header(
        &self,
        artifact: &ArtifactHeader,
        root: &Path,
    ) -> Result<(), InventoryError> {
        let shards = crate::candidate_files::split_set(&artifact.path.to_string_lossy())
            .into_iter()
            .map(PathBuf::from)
            .collect();
        let source = ModelPreviewSource {
            repository: artifact.repository.clone(),
            revision: artifact.revision.clone(),
            shards,
            additional_components: Vec::new(),
        };
        let cached = self.preview_artifact(&source).await?;
        for component in &cached.components {
            let header = self
                .cache
                .read_header(&component.header_digest)
                .or_else(|| component.acquired_header.clone())
                .ok_or_else(|| InventoryError::Internal("preview header cache miss".to_owned()))?;
            write_header_file(
                &header,
                component.component.size_bytes,
                &artifact.component_file(root, &component.component.path),
            )?;
        }
        Ok(())
    }

    /// The preview artifact of `source`: its components and their header digests, from the
    /// derived cache when it holds every header, else fetched and cached.
    async fn preview_artifact(
        &self,
        source: &ModelPreviewSource,
    ) -> Result<CachedArtifact, InventoryError> {
        validate_source(source)?;
        let evidence = serde_json::to_string(source)
            .map_err(|error| InventoryError::Internal(error.to_string()))?;
        let cached = self.cached_preview_artifact(source).filter(|artifact| {
            artifact
                .components
                .iter()
                .all(|component| self.cache.has_header(&component.header_digest))
        });
        Ok(match cached {
            Some(artifact) => artifact,
            None => {
                let artifact = self.acquire_preview_artifact(source).await?;
                self.cache
                    .write_index(ModelIndexKind::Artifact, &evidence, &artifact);
                artifact
            }
        })
    }

    /// Ensures every header named by `source` in `snapshot` is stored in the deduplicated header
    /// cache and returns virtual component metadata without materializing `.work` sparse files or
    /// running local file inspection.
    pub async fn prepare_preview_headers_from_repository_snapshot(
        &self,
        source: &ModelPreviewSource,
        snapshot: &HuggingFaceRepositorySnapshot,
    ) -> Result<VirtualPreviewHeaders, InventoryError> {
        validate_source(source)?;
        if snapshot.repository != source.repository || snapshot.commit != source.revision {
            return Err(InventoryError::Integrity(
                "repository snapshot does not match the preview source".to_owned(),
            ));
        }
        let selected = select_repository_snapshot_components(&snapshot.gguf_files, source)?;
        let fetched = futures_util::stream::iter(selected.into_iter().enumerate())
            .map(|(index, component)| async move {
                let file = HuggingFaceRepositoryFile {
                    path: component.path.clone(),
                    size_bytes: component.size_bytes,
                    content: component.content.clone(),
                };
                let digest = self
                    .ensure_hugging_face_gguf_header(&source.repository, &snapshot.commit, &file)
                    .await?;
                Ok::<_, InventoryError>((
                    index,
                    component.role,
                    VirtualPreviewHeader {
                        path: component.path,
                        size_bytes: component.size_bytes,
                        digest,
                    },
                ))
            })
            .buffer_unordered(6)
            .collect::<Vec<_>>()
            .await;
        let mut components = fetched
            .into_iter()
            .collect::<Result<Vec<_>, InventoryError>>()?;
        components.sort_by_key(|(index, _, _)| *index);
        let mut target_shards = Vec::new();
        let mut projector = None;
        for (_, role, header) in components {
            match role {
                ComponentRole::Weights | ComponentRole::Shard | ComponentRole::Draft => {
                    target_shards.push(header);
                }
                ComponentRole::Projector => {
                    if projector.is_some() {
                        return Err(InventoryError::InvalidRequest(
                            "model resolves more than one projector".to_owned(),
                        ));
                    }
                    projector = Some(header);
                }
                ComponentRole::Mtp | ComponentRole::Auxiliary => {}
            }
        }
        if target_shards.is_empty() {
            return Err(InventoryError::NotReady(
                "model has no runnable weights".to_owned(),
            ));
        }
        Ok(VirtualPreviewHeaders {
            repository: source.repository.clone(),
            commit: snapshot.commit.clone(),
            target_shards,
            projector,
        })
    }

    pub async fn prepare_preview_from_repository_snapshot(
        &self,
        source: &ModelPreviewSource,
        snapshot: &HuggingFaceRepositorySnapshot,
    ) -> Result<PreparedPreview, InventoryError> {
        validate_source(source)?;
        if snapshot.repository != source.repository || snapshot.commit != source.revision {
            return Err(InventoryError::Integrity(
                "repository snapshot does not match the preview source".to_owned(),
            ));
        }
        // A gated or private repository's saved read is served only to the credential that made it.
        let evidence = serde_json::to_string(source)
            .map_err(|error| InventoryError::Internal(error.to_string()))?
            + &self.restricted_access_scope(snapshot.gated || snapshot.private);
        let cached = self
            .cache
            .read_index::<CachedArtifact>(ModelIndexKind::Artifact, &evidence)
            .filter(|artifact| artifact_matches_source(artifact, source))
            .filter(|artifact| {
                artifact
                    .components
                    .iter()
                    .all(|component| self.cache.has_header(&component.header_digest))
            });
        let artifact = match cached {
            Some(artifact) => artifact,
            None => {
                let artifact = self
                    .acquire_preview_artifact_from_repository_snapshot(source, snapshot)
                    .await?;
                self.cache
                    .write_index(ModelIndexKind::Artifact, &evidence, &artifact);
                artifact
            }
        };
        let store = self.clone();
        perchcore_service_utils::blocking::run(move || store.materialize_preview(artifact))
            .await
    }

    async fn acquire_preview_artifact(
        &self,
        source: &ModelPreviewSource,
    ) -> Result<CachedArtifact, InventoryError> {
        let metadata = fetch_hub_model(
            &self.http,
            self.hub_token().as_deref(),
            self.client.endpoint(),
            &source.repository,
            &source.revision,
            None,
        )
        .await?;
        let HubModelFetch::Modified {
            model: metadata, ..
        } = metadata
        else {
            return Err(InventoryError::Upstream(
                "Hugging Face returned not modified without cached metadata".to_owned(),
            ));
        };
        if metadata.siblings.len() > MAX_HUB_SIBLINGS {
            return Err(InventoryError::Integrity(
                "Hugging Face metadata contains too many files".to_owned(),
            ));
        }
        let commit = metadata
            .sha
            .filter(|commit| commit == &source.revision)
            .ok_or_else(|| {
                InventoryError::Integrity(
                    "preview revision did not resolve to the requested immutable commit".to_owned(),
                )
            })?;
        let selected = select_artifact_components(&metadata.siblings, source)?;
        let mut components = Vec::with_capacity(selected.len());
        for selected in selected {
            let sibling = selected.sibling;
            let (size, content) = sibling_identity(sibling)?;
            let component = ModelComponent {
                path: PathBuf::from(&sibling.rfilename),
                role: selected.role,
                size_bytes: size,
                content,
                shard_index: selected.shard_index,
                relationship: selected.relationship,
            };
            let header = fetch_header(
                &self.http,
                self.hub_token().as_deref(),
                self.client.endpoint(),
                &source.repository,
                &commit,
                &component.path,
                size,
                &crate::remote_header::cached_sharing(&self.cache),
            )
            .await?;
            let header_digest = self.write_header(&header);
            components.push(CachedComponent {
                component,
                header_digest,
                acquired_header: Some(header),
            });
        }
        Ok(CachedArtifact {
            repository: source.repository.clone(),
            commit,
            primary_gguf: source.shards[0].clone(),
            components,
        })
    }

    async fn acquire_preview_artifact_from_repository_snapshot(
        &self,
        source: &ModelPreviewSource,
        snapshot: &HuggingFaceRepositorySnapshot,
    ) -> Result<CachedArtifact, InventoryError> {
        let selected = select_repository_snapshot_components(&snapshot.gguf_files, source)?;
        let fetched = futures_util::stream::iter(selected.into_iter().enumerate())
            .map(|(index, component)| async move {
                let header = self
                    .hugging_face_gguf_header(
                        &source.repository,
                        &snapshot.commit,
                        &HuggingFaceRepositoryFile {
                            path: component.path.clone(),
                            size_bytes: component.size_bytes,
                            content: component.content.clone(),
                        },
                        &[],
                    )
                    .await?;
                Ok::<_, InventoryError>((
                    index,
                    CachedComponent {
                        component,
                        header_digest: header.digest,
                        acquired_header: Some(header.bytes),
                    },
                ))
            })
            .buffer_unordered(6)
            .collect::<Vec<_>>()
            .await;
        let mut components = fetched
            .into_iter()
            .collect::<Result<Vec<_>, InventoryError>>()?;
        components.sort_by_key(|(index, _)| *index);
        Ok(CachedArtifact {
            repository: source.repository.clone(),
            commit: snapshot.commit.clone(),
            primary_gguf: source.shards[0].clone(),
            components: components
                .into_iter()
                .map(|(_, component)| component)
                .collect(),
        })
    }

    fn materialize_preview(
        &self,
        artifact: CachedArtifact,
    ) -> Result<PreparedPreview, InventoryError> {
        let workspace = self
            .cache
            .workspace()
            .map_err(|error| InventoryError::Io(error.to_string()))?;
        for cached in &artifact.components {
            let loaded;
            let bytes: &[u8] = match &cached.acquired_header {
                Some(bytes) => bytes,
                None => {
                    loaded = self
                        .cache
                        .read_header(&cached.header_digest)
                        .ok_or_else(|| {
                            InventoryError::Internal("preview header cache miss".to_owned())
                        })?;
                    &loaded
                }
            };
            write_header_file(
                bytes,
                cached.component.size_bytes,
                &workspace.path().join(&cached.component.path),
            )?;
        }
        let components = artifact
            .components
            .iter()
            .map(|component| component.component.clone())
            .collect::<Vec<_>>();
        let content = content_id(&components);
        let source_fingerprint =
            format!("{}:{}:{}", artifact.repository, artifact.commit, content.0);
        let id = InventoryEntryId(format!(
            "mdl_{:x}",
            Sha256::digest(source_fingerprint.as_bytes())
        ));
        let timestamp = now();
        let location = ModelLocation::Directory {
            source_id: "remote_preview".to_owned(),
            root: workspace.path().to_path_buf(),
            components: components.clone(),
            total_bytes: components
                .iter()
                .map(|component| component.size_bytes)
                .fold(0_u64, u64::saturating_add),
            integrity: Integrity::Verified {
                method: "immutable_huggingface_revision_and_header_digest".to_owned(),
            },
        };
        let source = ModelSource::HuggingFace {
            repository: artifact.repository.clone(),
            requested_revision: artifact.commit.clone(),
            commit: artifact.commit.clone(),
            metadata: None,
        };
        let primary = workspace.path().join(&artifact.primary_gguf);
        let model = build_model(
            id,
            content,
            timestamp,
            timestamp,
            source,
            location,
            &primary,
            false,
            &self.cache,
        )?;
        let resolved = ResolvedModel {
            model,
            components: components
                .iter()
                .map(|component| ResolvedComponent {
                    path: workspace.path().join(&component.path),
                    role: component.role.clone(),
                    shard_index: component.shard_index,
                    relationship: component.relationship.clone(),
                })
                .collect(),
        };
        Ok(PreparedPreview {
            model: resolved,
            repository: artifact.repository,
            commit: artifact.commit,
            components,
            headers: artifact
                .components
                .iter()
                .map(|component| PreparedPreviewHeader {
                    path: component.component.path.clone(),
                    digest: component.header_digest.clone(),
                })
                .collect(),
            artifact_fingerprint: source_fingerprint,
            _workspace: workspace,
        })
    }
}

fn validate_source(source: &ModelPreviewSource) -> Result<(), InventoryError> {
    let valid_repository = valid_repository(&source.repository);
    let valid_revision = (40..=64).contains(&source.revision.len())
        && source
            .revision
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte));
    let mut selected_paths = std::collections::BTreeSet::new();
    let valid_shards = !source.shards.is_empty()
        && source.shards.len() <= MAX_MODEL_COMPONENTS as usize
        && source
            .shards
            .iter()
            .all(|path| valid_gguf_path(path) && selected_paths.insert(path));
    let valid_additional = source.shards.len() + source.additional_components.len()
        <= MAX_MODEL_COMPONENTS as usize
        && source.additional_components.iter().all(|component| {
            valid_gguf_path(&component.path)
                && crate::candidate_files::split_shard(&component.path).is_none()
                && selected_paths.insert(&component.path)
        });
    if valid_repository && valid_revision && valid_shards && valid_additional {
        Ok(())
    } else {
        Err(InventoryError::InvalidRequest(
            "preview requires owner/repository, an immutable hexadecimal commit, and unique relative GGUF components with supported execution roles"
                .to_owned(),
        ))
    }
}

fn valid_repository(repository: &str) -> bool {
    let mut parts = repository.split('/');
    parts.next().is_some_and(valid_repository_part)
        && parts.next().is_some_and(valid_repository_part)
        && parts.next().is_none()
}

fn valid_repository_part(part: &str) -> bool {
    !part.is_empty()
        && part != "."
        && part != ".."
        && part
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
}

fn valid_hub_revision(revision: &str) -> bool {
    !revision.is_empty()
        && revision.len() <= 200
        && revision != "."
        && revision != ".."
        && revision
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'/'))
        && revision
            .split('/')
            .all(|part| !part.is_empty() && part != "." && part != "..")
}

fn valid_gguf_path(path: &Path) -> bool {
    !path.as_os_str().is_empty()
        && path.is_relative()
        && path
            .components()
            .all(|component| matches!(component, std::path::Component::Normal(_)))
        && path
            .extension()
            .and_then(|value| value.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
}

fn artifact_matches_source(artifact: &CachedArtifact, source: &ModelPreviewSource) -> bool {
    let Some(primary_gguf) = source.primary_gguf() else {
        return false;
    };
    if artifact.repository != source.repository
        || artifact.commit != source.revision
        || artifact.primary_gguf != primary_gguf
    {
        return false;
    }
    let primary_paths = &source.shards;
    if artifact.components.len() != primary_paths.len() + source.additional_components.len() {
        return false;
    }
    let mut paths = std::collections::BTreeSet::new();
    let structurally_valid = artifact.components.iter().all(|cached| {
        cached.component.size_bytes > 0
            && valid_hex_digest(&cached.header_digest, 64, 64)
            && valid_published_identity(&cached.component.content)
            && paths.insert(&cached.component.path)
    });
    let primary_valid = primary_paths.iter().enumerate().all(|(index, path)| {
        artifact.components.iter().any(|cached| {
            cached.component.path == *path
                && if primary_paths.len() == 1 {
                    cached.component.role == ComponentRole::Weights
                        && cached.component.shard_index.is_none()
                } else {
                    cached.component.role == ComponentRole::Shard
                        && cached.component.shard_index == Some(index as u32 + 1)
                }
        })
    });
    let additional_valid = source.additional_components.iter().all(|expected| {
        artifact.components.iter().any(|cached| {
            cached.component.path == expected.path
                && cached.component.role == expected.role.component_role()
                && cached.component.shard_index.is_none()
                && cached.component.relationship
                    == Some(component_relationship(expected, primary_gguf))
        })
    });
    structurally_valid && primary_valid && additional_valid
}

fn select_artifact_components<'a>(
    siblings: &'a [HubSibling],
    source: &ModelPreviewSource,
) -> Result<Vec<SelectedComponent<'a>>, InventoryError> {
    let primary_gguf = source
        .primary_gguf()
        .ok_or_else(|| InventoryError::InvalidRequest("preview has no shards".to_owned()))?;
    let split = source.shards.len() > 1;
    let mut selected = source
        .shards
        .iter()
        .enumerate()
        .map(|(index, path)| {
            let sibling = siblings
                .iter()
                .find(|sibling| Path::new(&sibling.rfilename) == path)
                .ok_or_else(|| {
                    InventoryError::Integrity(format!("missing preview shard {}", path.display()))
                })?;
            Ok(SelectedComponent {
                sibling,
                role: if split {
                    ComponentRole::Shard
                } else {
                    ComponentRole::Weights
                },
                shard_index: split.then_some(index as u32 + 1),
                relationship: None,
            })
        })
        .collect::<Result<Vec<_>, InventoryError>>()?;
    for additional in &source.additional_components {
        let sibling = siblings
            .iter()
            .find(|sibling| Path::new(&sibling.rfilename) == additional.path)
            .ok_or_else(|| {
                InventoryError::Integrity(format!(
                    "preview component {} does not exist",
                    additional.path.display()
                ))
            })?;
        selected.push(SelectedComponent {
            sibling,
            role: additional.role.component_role(),
            shard_index: None,
            relationship: Some(component_relationship(additional, primary_gguf)),
        });
    }
    if selected.len() > MAX_MODEL_COMPONENTS as usize {
        return Err(InventoryError::Integrity(
            "preview artifact contains too many selected components".to_owned(),
        ));
    }
    Ok(selected)
}

fn select_repository_snapshot_components(
    files: &[HuggingFaceRepositoryFile],
    source: &ModelPreviewSource,
) -> Result<Vec<ModelComponent>, InventoryError> {
    let primary_gguf = source
        .primary_gguf()
        .ok_or_else(|| InventoryError::InvalidRequest("preview has no shards".to_owned()))?;
    let primary_paths = &source.shards;
    let mut selected = primary_paths
        .iter()
        .enumerate()
        .map(|(index, path)| {
            let file = files
                .iter()
                .find(|file| file.path == *path)
                .ok_or_else(|| {
                    InventoryError::Integrity(format!(
                        "preview GGUF {} does not exist in the repository snapshot",
                        path.display()
                    ))
                })?;
            Ok(ModelComponent {
                path: file.path.clone(),
                role: if primary_paths.len() == 1 {
                    ComponentRole::Weights
                } else {
                    ComponentRole::Shard
                },
                size_bytes: file.size_bytes,
                content: file.content.clone(),
                shard_index: (primary_paths.len() > 1).then_some(index as u32 + 1),
                relationship: None,
            })
        })
        .collect::<Result<Vec<_>, InventoryError>>()?;
    for additional in &source.additional_components {
        let file = files
            .iter()
            .find(|file| file.path == additional.path)
            .ok_or_else(|| {
                InventoryError::Integrity(format!(
                    "preview component {} does not exist in the repository snapshot",
                    additional.path.display()
                ))
            })?;
        selected.push(ModelComponent {
            path: file.path.clone(),
            role: additional.role.component_role(),
            size_bytes: file.size_bytes,
            content: file.content.clone(),
            shard_index: None,
            relationship: Some(component_relationship(additional, primary_gguf)),
        });
    }
    if selected.len() > MAX_MODEL_COMPONENTS as usize {
        return Err(InventoryError::Integrity(
            "preview artifact contains too many selected components".to_owned(),
        ));
    }
    Ok(selected)
}

fn component_relationship(
    component: &perchcore_service_contracts::ModelPreviewComponentSource,
    primary: &Path,
) -> ComponentRelationship {
    match &component.role {
        perchcore_service_contracts::ModelPreviewComponentRole::Projector => {
            ComponentRelationship::ProjectorFor {
                projector: component.path.clone(),
                model: primary.to_path_buf(),
            }
        }
        perchcore_service_contracts::ModelPreviewComponentRole::Draft { method } => {
            ComponentRelationship::DraftFor {
                draft: component.path.clone(),
                model: primary.to_path_buf(),
                method: method.clone(),
            }
        }
        perchcore_service_contracts::ModelPreviewComponentRole::Mtp => {
            ComponentRelationship::MtpFor {
                mtp: component.path.clone(),
                model: primary.to_path_buf(),
            }
        }
    }
}

fn sibling_identity(sibling: &HubSibling) -> Result<(u64, ContentIdentity), InventoryError> {
    if let Some(lfs) = sibling.lfs.as_ref() {
        validate_component_size(&sibling.rfilename, lfs.size)?;
        if sibling.size.is_some_and(|size| size != lfs.size)
            || !valid_hex_digest(&lfs.sha256, 64, 64)
        {
            return Err(InventoryError::Integrity(format!(
                "{} has inconsistent LFS identity metadata",
                sibling.rfilename
            )));
        }
        return Ok((
            lfs.size,
            ContentIdentity::Sha256 {
                value: lfs.sha256.to_ascii_lowercase(),
            },
        ));
    }
    let size = sibling.size.ok_or_else(|| {
        InventoryError::Integrity(format!("{} has no published size", sibling.rfilename))
    })?;
    validate_component_size(&sibling.rfilename, size)?;
    let oid = sibling.blob_id.clone().ok_or_else(|| {
        InventoryError::Integrity(format!("{} has no content identity", sibling.rfilename))
    })?;
    if !valid_hex_digest(&oid, 40, 64) {
        return Err(InventoryError::Integrity(format!(
            "{} has an invalid Git object identity",
            sibling.rfilename
        )));
    }
    Ok((size, ContentIdentity::GitOid { value: oid }))
}

fn valid_hex_digest(value: &str, minimum: usize, maximum: usize) -> bool {
    (minimum..=maximum).contains(&value.len())
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn valid_published_identity(identity: &ContentIdentity) -> bool {
    match identity {
        ContentIdentity::Sha256 { value } => valid_hex_digest(value, 64, 64),
        ContentIdentity::GitOid { value } => valid_hex_digest(value, 40, 64),
        _ => false,
    }
}

fn validate_component_size(path: &str, size: u64) -> Result<(), InventoryError> {
    if size == 0 || size > MAX_COMPONENT_LOGICAL_BYTES {
        return Err(InventoryError::Integrity(format!(
            "{path} has an invalid logical size"
        )));
    }
    Ok(())
}

pub(crate) async fn bounded_response_bytes(
    mut response: reqwest::Response,
    maximum_bytes: usize,
) -> Result<Vec<u8>, InventoryError> {
    if response
        .content_length()
        .is_some_and(|length| length > maximum_bytes as u64)
    {
        return Err(InventoryError::Upstream(
            "upstream metadata response exceeds its size bound".to_owned(),
        ));
    }
    let mut bytes = Vec::with_capacity(
        response
            .content_length()
            .and_then(|length| usize::try_from(length).ok())
            .unwrap_or(0),
    );
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|error| InventoryError::Upstream(error.to_string()))?
    {
        if bytes.len().saturating_add(chunk.len()) > maximum_bytes {
            return Err(InventoryError::Upstream(
                "upstream metadata response exceeds its size bound".to_owned(),
            ));
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

/// The Hub URL of one file of a repository at a commit.
pub(crate) fn resolve_url(
    endpoint: &str,
    repository: &str,
    commit: &str,
    path: &Path,
) -> Result<reqwest::Url, InventoryError> {
    let mut url = reqwest::Url::parse(endpoint)
        .map_err(|error| InventoryError::Internal(error.to_string()))?;
    {
        let mut segments = url
            .path_segments_mut()
            .map_err(|()| InventoryError::Internal("invalid hub endpoint".to_owned()))?;
        segments.pop_if_empty();
        for segment in repository.split('/') {
            segments.push(segment);
        }
        segments.push("resolve").push(commit);
        for component in path.components() {
            if let std::path::Component::Normal(segment) = component {
                segments.push(&segment.to_string_lossy());
            }
        }
    }
    Ok(url)
}

/// One remote file read by exact range requests. After the first request it reads from the
/// location the Hub redirected to, without the Hub credential, so later ranges skip the redirect.
#[derive(Clone)]
pub(crate) struct RemoteRanges<'a> {
    http: &'a reqwest::Client,
    token: Option<&'a str>,
    url: reqwest::Url,
    hub_host: Option<String>,
    logical_size: u64,
}

impl<'a> RemoteRanges<'a> {
    pub(crate) fn new(
        http: &'a reqwest::Client,
        token: Option<&'a str>,
        endpoint: &str,
        repository: &str,
        commit: &str,
        path: &Path,
        logical_size: u64,
    ) -> Result<Self, InventoryError> {
        let url = resolve_url(endpoint, repository, commit, path)?;
        Ok(Self {
            http,
            token,
            hub_host: url.host_str().map(ToOwned::to_owned),
            url,
            logical_size,
        })
    }

    /// The file at `url` outside the Hub, read without a credential. Its length is the total of
    /// the server's answer to a one-byte range request.
    pub(crate) async fn open_url(
        http: &'a reqwest::Client,
        url: reqwest::Url,
    ) -> Result<Self, InventoryError> {
        let response =
            send_hub_request(|| http.get(url.clone()).header(RANGE, "bytes=0-0")).await?;
        let logical_size = response
            .headers()
            .get(CONTENT_RANGE)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.strip_prefix("bytes 0-0/"))
            .and_then(|total| total.parse::<u64>().ok())
            .filter(|_| response.status() == reqwest::StatusCode::PARTIAL_CONTENT)
            .ok_or_else(|| {
                InventoryError::Upstream(format!(
                    "{url} did not answer a range request (HTTP {})",
                    response.status()
                ))
            })?;
        Ok(Self {
            http,
            token: None,
            url: response.url().clone(),
            hub_host: None,
            logical_size,
        })
    }

    pub(crate) fn logical_length(&self) -> usize {
        usize::try_from(self.logical_size).unwrap_or(usize::MAX)
    }

    /// Exactly the bytes `start..end` of the file.
    pub(crate) async fn read(
        &mut self,
        start: usize,
        end: usize,
    ) -> Result<Vec<u8>, InventoryError> {
        let range_length = end.saturating_sub(start);
        let expected_start = u64::try_from(start)
            .map_err(|_| InventoryError::Internal("range length overflow".to_owned()))?;
        let expected_length = u64::try_from(range_length)
            .map_err(|_| InventoryError::Internal("range length overflow".to_owned()))?;
        let expected_end = u64::try_from(end)
            .map_err(|_| InventoryError::Internal("range length overflow".to_owned()))?;
        if range_length == 0 || expected_end > self.logical_size {
            return Err(InventoryError::Internal("invalid header range".to_owned()));
        }
        let range = format!("bytes={start}-{}", end - 1);
        let token = self
            .token
            .filter(|_| self.url.host_str() == self.hub_host.as_deref());
        let url = self.url.clone();
        let (mut response, credentialed) = send_with_credential_fallback(token, || {
            self.http.get(url.clone()).header(RANGE, &range)
        })
        .await?;
        if let Some(refusal) = classify_hub_response_refusal(&response, credentialed) {
            return Err(hub_refusal_error(refusal));
        }
        if !response.status().is_success() {
            return Err(InventoryError::Upstream(format!(
                "GGUF header request returned HTTP {}",
                response.status()
            )));
        }
        let complete_response = expected_start == 0
            && expected_end == self.logical_size
            && response.status().as_u16() == 200;
        let valid_partial = response.status().as_u16() == 206
            && response
                .headers()
                .get(CONTENT_RANGE)
                .and_then(|value| value.to_str().ok())
                .is_some_and(|value| {
                    valid_content_range(value, expected_start, expected_end, self.logical_size)
                });
        if !complete_response && !valid_partial {
            return Err(InventoryError::Upstream(
                "GGUF source did not honor the exact bounded range request".to_owned(),
            ));
        }
        if response.content_length() != Some(expected_length) {
            return Err(InventoryError::Upstream(
                "GGUF header response length did not match its content range".to_owned(),
            ));
        }
        self.url = response.url().clone();
        let mut bytes = Vec::with_capacity(range_length);
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|error| InventoryError::Upstream(error.to_string()))?
        {
            if bytes.len().saturating_add(chunk.len()) > range_length {
                return Err(InventoryError::Upstream(
                    "GGUF header response exceeded its requested range".to_owned(),
                ));
            }
            bytes.extend_from_slice(&chunk);
        }
        if bytes.len() != range_length {
            return Err(InventoryError::Upstream(
                "GGUF header response ended before its requested range".to_owned(),
            ));
        }
        Ok(bytes)
    }
}

/// Every byte of a remote GGUF through its aligned tensor-data offset (see `remote_header`),
/// when the engine's parser accepts it.
async fn fetch_header(
    http: &reqwest::Client,
    token: Option<&str>,
    endpoint: &str,
    repository: &str,
    commit: &str,
    path: &Path,
    logical_size: u64,
    sharing: &crate::remote_header::Sharing<'_>,
) -> Result<Vec<u8>, InventoryError> {
    let mut remote = RemoteRanges::new(
        http,
        token,
        endpoint,
        repository,
        commit,
        path,
        logical_size,
    )?;
    let header = crate::remote_header::read_header(&mut remote, &[], sharing).await?;
    match header_verdict(header).await? {
        (header, Ok(())) => Ok(header),
        (_, Err(detail)) => Err(InventoryError::Integrity(detail)),
    }
}

/// A complete header and whether the engine's parser accepts it, or why not.
async fn header_verdict(header: Vec<u8>) -> Result<(Vec<u8>, Result<(), String>), InventoryError> {
    perchcore_service_utils::blocking::run(move || {
        let header = Arc::new(header);
        let verdict = match header_prefix(&header) {
            Ok(HeaderPrefix::Complete(length)) if length >= header.len() => Ok(()),
            Ok(_) => Err("the GGUF header's layout is inconsistent".to_owned()),
            Err(InventoryError::Integrity(detail)) => Err(detail),
            Err(error) => return Err(error),
        };
        // The directory read for the verdict, which shared the bytes, is gone.
        Ok((Arc::unwrap_or_clone(header), verdict))
    })
    .await
}

/// What a GGUF prefix says about its header.
pub(crate) enum HeaderPrefix {
    Complete(usize),
    Truncated,
}

/// The aligned tensor-data offset of a GGUF prefix, `Truncated` when the prefix ends before the
/// header does, or an integrity error when the header itself is invalid: reading further can't
/// change that verdict.
pub(crate) fn header_prefix(prefix: &Arc<Vec<u8>>) -> Result<HeaderPrefix, InventoryError> {
    let parsed = perchcore_artifacts::gguf::read_header(Arc::clone(prefix)).and_then(|directory| {
        directory.require_execution_byte_order()?;
        Ok(directory)
    });
    let directory = match crate::gguf::known_tensors(parsed) {
        Ok(directory) => directory,
        Err(perchcore_artifacts::Error::Truncated { .. }) => return Ok(HeaderPrefix::Truncated),
        Err(error) => return Err(InventoryError::Integrity(error.to_string())),
    };
    usize::try_from(directory.data_offset)
        .map(HeaderPrefix::Complete)
        .map_err(|_| InventoryError::Integrity("GGUF header is too large".to_owned()))
}

fn valid_content_range(
    value: &str,
    expected_start: u64,
    expected_end: u64,
    logical_size: u64,
) -> bool {
    let Some(value) = value.strip_prefix("bytes ") else {
        return false;
    };
    let Some((range, total)) = value.split_once('/') else {
        return false;
    };
    let Some((start, end)) = range.split_once('-') else {
        return false;
    };
    start.parse::<u64>().ok() == Some(expected_start)
        && end.parse::<u64>().ok() == expected_end.checked_sub(1)
        && total.parse::<u64>().ok() == Some(logical_size)
}

/// A gated or private repository's files refused with 401: no token was presented, or the Hub
/// rejected it even after the anonymous retry. A `GatedRepo` 403 without a token means the same.
pub(crate) fn hub_sign_in_required() -> InventoryError {
    InventoryError::ModelOperation {
        code: "hugging_face_sign_in_required".to_owned(),
        message: "Sign in to Hugging Face to use this model.".to_owned(),
        retryable: false,
    }
}

/// A gated repository's files refused with 403 (`X-Error-Code: GatedRepo`) to a presented token:
/// the account is signed in but hasn't accepted the repository's terms or hasn't been granted
/// access.
pub(crate) fn hub_terms_required() -> InventoryError {
    InventoryError::ModelOperation {
        code: "hugging_face_terms_required".to_owned(),
        message: "Accept this model's terms on Hugging Face, then try again. Some models also need the author's approval.".to_owned(),
        retryable: false,
    }
}

/// A non-gated HTTP 403 refusal from Hugging Face (for example, a regional block carrying
/// `x-error-message: This model is not available in your region.`).
pub(crate) fn hub_access_refused(reason: Option<String>) -> InventoryError {
    InventoryError::ModelOperation {
        code: "hugging_face_access_refused".to_owned(),
        message: hub_forbidden_message(reason.as_deref()),
        retryable: false,
    }
}

pub(crate) fn hub_refusal_error(refusal: HubAccessRefusal) -> InventoryError {
    match refusal {
        HubAccessRefusal::SignInRequired => hub_sign_in_required(),
        HubAccessRefusal::TermsRequired => hub_terms_required(),
        HubAccessRefusal::Forbidden { reason } => hub_access_refused(reason),
    }
}

/// A repository whose metadata the Hub refuses: it doesn't exist, or it's private or gated and this
/// request has no access. The Hub answers an anonymous request for a missing repository with 401,
/// so neither status tells them apart. A gated repository shows its metadata, and its refused files
/// get [`hub_sign_in_required`] or [`hub_terms_required`].
pub(crate) fn hub_repository_not_found() -> InventoryError {
    InventoryError::ModelOperation {
        code: "hugging_face_repository_not_found".to_owned(),
        message: "Repository not found, or it's private or gated. Check the name, or sign in to Hugging Face if you have access.".to_owned(),
        retryable: false,
    }
}

/// A repository whose commit lists no GGUF file (safetensors only, say): nothing in it can be used.
pub(crate) fn hub_repository_without_gguf() -> InventoryError {
    InventoryError::ModelOperation {
        code: "hugging_face_repository_without_gguf".to_owned(),
        message: "This repository has no GGUF files PerchCore can use.".to_owned(),
        retryable: false,
    }
}

/// One Hub request with the configured token as its Bearer credential when there is one, through
/// [`send_hub_request`]. Hugging Face rejects an expired or revoked token outright (401), even for
/// public repositories, so a rejected credential falls back to an anonymous request. Also returns
/// whether the final response answered a request that presented the token.
pub(crate) async fn send_with_credential_fallback(
    token: Option<&str>,
    request: impl Fn() -> reqwest::RequestBuilder,
) -> Result<(reqwest::Response, bool), InventoryError> {
    if let Some(token) = token {
        let response = send_hub_request(|| request().bearer_auth(token)).await?;
        if response.status() != reqwest::StatusCode::UNAUTHORIZED {
            return Ok((response, true));
        }
        tracing::debug!("Hugging Face rejected the configured token; retrying anonymously");
    }
    Ok((send_hub_request(&request).await?, false))
}

/// A Hub metadata GET through [`send_with_credential_fallback`].
pub(crate) async fn send_hub_get(
    http: &reqwest::Client,
    token: Option<&str>,
    url: reqwest::Url,
) -> Result<reqwest::Response, InventoryError> {
    send_with_credential_fallback(token, || http.get(url.clone()))
        .await
        .map(|(response, _)| response)
}

impl ManagedModelStore {
    /// Resolves which repository file each unresolved `hf.co` Ollama pull is, by matching the
    /// pull's SHA-256 against the repository's files, and caches the answer (no match included).
    /// Returns the enabled Ollama locations to rescan when any pull resolved to a file; a pull
    /// whose repository can't be read stays unresolved and is tried again on a later scan.
    pub(crate) async fn resolve_ollama_hub_files(&self) -> BTreeSet<PathBuf> {
        let Ok(configuration) = self.local_models_configuration() else {
            return BTreeSet::new();
        };
        let roots = configuration.roots;
        let cache = self.cache.clone();
        let scanned = roots.clone();
        let unresolved = perchcore_service_utils::blocking::run(move || {
            crate::local_roots::unresolved_ollama_hub_pulls(&scanned, &cache)
        })
        .await;
        let store = Arc::new(self.clone());
        let mut resolved_any = false;
        for (repository, sha256) in unresolved {
            let snapshot = match refresh_hugging_face_repository(
                &store,
                HuggingFaceRepositoryRequest {
                    repository: repository.clone(),
                    revision: "main".to_owned(),
                },
            )
            .await
            {
                Ok(snapshot) => snapshot,
                Err(InventoryError::NotFound(_)) => {
                    crate::local_roots::write_ollama_hub_file(
                        &self.cache,
                        &repository,
                        &sha256,
                        &crate::local_roots::OllamaHubFile { file: None },
                    );
                    continue;
                }
                Err(error) => {
                    tracing::debug!(%error, repository = %repository, "Ollama pull's repository is unavailable");
                    continue;
                }
            };
            let file = snapshot
                .gguf_files
                .iter()
                .find(|file| matches!(&file.content, ContentIdentity::Sha256 { value } if value == &sha256))
                .map(|file| file.path.to_string_lossy().replace('\\', "/"));
            resolved_any |= file.is_some();
            crate::local_roots::write_ollama_hub_file(
                &self.cache,
                &repository,
                &sha256,
                &crate::local_roots::OllamaHubFile { file },
            );
        }
        if !resolved_any {
            return BTreeSet::new();
        }
        roots
            .into_iter()
            .filter(|root| {
                root.enabled
                    && root.kind == perchcore_service_contracts::models::ModelRootKind::Ollama
            })
            .map(|root| crate::identity::stable_path(&root.path))
            .collect()
    }
}

/// A repository snapshot. An immutable commit already cached is served without a request, since
/// its files and lineage can never change; anything else is refreshed.
pub async fn pinned_hugging_face_repository(
    models: &Arc<ManagedModelStore>,
    request: HuggingFaceRepositoryRequest,
) -> Result<HuggingFaceRepositorySnapshot, InventoryError> {
    validate_repository_request(&request)?;
    if immutable_commit(request.revision.clone()).is_some()
        && let Some(cached) = cached_hugging_face_repository(models, &request)
    {
        return Ok(cached);
    }
    refresh_hugging_face_repository(models, request).await
}

/// The repository snapshot last read for `request`, without a request: an immutable commit's
/// own snapshot, or a branch's latest known one.
#[must_use]
pub fn cached_hugging_face_repository(
    models: &ManagedModelStore,
    request: &HuggingFaceRepositoryRequest,
) -> Option<HuggingFaceRepositorySnapshot> {
    validate_repository_request(request).ok()?;
    let cache_key = repository_cache_key(models.client.endpoint(), request);
    models
        .cache
        .read_index::<CachedHuggingFaceRepositorySnapshot>(
            ModelIndexKind::HuggingFaceRepositorySnapshot,
            &cache_key,
        )
        .filter(|cached| {
            immutable_commit(request.revision.clone()).is_none()
                || cached.snapshot.commit == request.revision
        })
        .map(|cached| cached.snapshot)
}

fn classification_evidence(
    digest: &str,
    architectures: &crate::candidate_files::RecognizedArchitectures,
) -> String {
    format!(
        "candidate-classification-v8:{}:{digest}:{}",
        crate::gguf::RULES,
        architectures.key()
    )
}

fn remote_header_evidence(endpoint: &str, repository: &str, commit: &str, path: &Path) -> String {
    format!("{endpoint}:{repository}@{commit}/{}", path.display())
}

/// One remote GGUF header: every byte through the aligned tensor-data offset, and its sha256.
#[derive(Clone, Debug)]
pub struct RemoteGgufHeader {
    pub digest: String,
    pub bytes: Vec<u8>,
}

/// What reading one remote file's header found: its bytes (stored in the header cache by
/// digest), or why the engine can't read it, with the bytes when the header is complete but
/// invalid (a tensor type the engine doesn't know). Both are facts of the immutable file, so
/// neither is fetched again.
#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct CachedRemoteGgufHeader {
    content: ContentIdentity,
    header: CachedRemoteHeader,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
enum CachedRemoteHeader {
    Read {
        digest: String,
    },
    Unreadable {
        detail: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        digest: Option<String>,
    },
}

impl CachedRemoteHeader {
    fn digest(&self) -> Option<&str> {
        match self {
            Self::Read { digest } => Some(digest),
            Self::Unreadable { digest, .. } => digest.as_deref(),
        }
    }
}

impl ManagedModelStore {
    /// Ensures the header of one file of an immutable repository snapshot is in the deduplicated
    /// header cache and returns its sha256 digest without reassembling the full header bytes on a
    /// cache hit.
    pub async fn ensure_hugging_face_gguf_header(
        &self,
        repository: &str,
        commit: &str,
        file: &HuggingFaceRepositoryFile,
    ) -> Result<String, InventoryError> {
        let store = self.clone();
        let repo = repository.to_owned();
        let rev = commit.to_owned();
        let cached_file = file.clone();
        let cached = perchcore_service_utils::blocking::run(move || {
            match store.cached_hugging_face_header(&repo, &rev, &cached_file) {
                Some(CachedRemoteHeader::Unreadable { detail, .. }) => {
                    Some(Err(InventoryError::Integrity(detail)))
                }
                Some(CachedRemoteHeader::Read { digest }) if store.cache.has_header(&digest) => {
                    Some(Ok(digest))
                }
                _ => None,
            }
        })
        .await;
        if let Some(result) = cached {
            return result;
        }
        self.hugging_face_gguf_header(repository, commit, file, &[])
            .await
            .map(|header| header.digest)
    }

    /// The header of one file of an immutable repository snapshot, fetched by range requests once
    /// and then served from the header cache. `references` are headers of other files of the same
    /// repository, whose large metadata entries (a shared tokenizer) this file's header most
    /// likely holds too (see `remote_header`).
    pub async fn hugging_face_gguf_header(
        &self,
        repository: &str,
        commit: &str,
        file: &HuggingFaceRepositoryFile,
        references: &[&[u8]],
    ) -> Result<RemoteGgufHeader, InventoryError> {
        let evidence =
            remote_header_evidence(self.client.endpoint(), repository, commit, &file.path);
        match self.cached_hugging_face_header(repository, commit, file) {
            Some(CachedRemoteHeader::Unreadable { detail, .. }) => {
                return Err(InventoryError::Integrity(detail));
            }
            Some(CachedRemoteHeader::Read { digest }) => {
                let cache = self.cache.clone();
                let cached = perchcore_service_utils::blocking::run(move || {
                    cache
                        .read_header(&digest)
                        .map(|bytes| RemoteGgufHeader { digest, bytes })
                })
                .await;
                if let Some(cached) = cached {
                    return Ok(cached);
                }
            }
            None => {}
        }
        let token = self.hub_token();
        let mut remote = RemoteRanges::new(
            &self.http,
            token.as_deref(),
            self.client.endpoint(),
            repository,
            commit,
            &file.path,
            file.size_bytes,
        )?;
        // Entries this read fetches because no stored header holds them and no other read is
        // fetching them: claimed until this header is stored below, so reads of the same
        // tokenizer wait and borrow it instead of fetching it too.
        let claims = std::sync::Mutex::new(Vec::new());
        let held = &claims;
        let cache = &self.cache;
        let sharing = move |head: Vec<u8>| -> futures_util::future::BoxFuture<'_, Vec<Vec<u8>>> {
            Box::pin(async move {
                match cache.lend_or_claim(&head).await {
                    crate::header_cache::Lending::Lent(headers) => headers,
                    crate::header_cache::Lending::Claimed(claim) => {
                        if let Ok(mut claims) = held.lock() {
                            claims.push(claim);
                        }
                        Vec::new()
                    }
                }
            })
        };
        let (bytes, verdict) =
            match crate::remote_header::read_header(&mut remote, references, &sharing).await {
                Ok(bytes) => header_verdict(bytes).await?,
                Err(InventoryError::Integrity(detail)) => (Vec::new(), Err(detail)),
                Err(error) => return Err(error),
            };
        let store = self.clone();
        let content = file.content.clone();
        perchcore_service_utils::blocking::run(move || {
            let digest = (!bytes.is_empty()).then(|| store.write_header(&bytes));
            let header = match (&verdict, digest.clone()) {
                (Ok(()), Some(digest)) => CachedRemoteHeader::Read { digest },
                (Ok(()), None) => CachedRemoteHeader::Unreadable {
                    detail: "the GGUF header is empty".to_owned(),
                    digest: None,
                },
                (Err(detail), digest) => CachedRemoteHeader::Unreadable {
                    detail: detail.clone(),
                    digest,
                },
            };
            store.cache.write_index(
                ModelIndexKind::HuggingFaceGgufHeader,
                &evidence,
                &CachedRemoteGgufHeader { content, header },
            );
            match (verdict, digest) {
                (Ok(()), Some(digest)) => Ok(RemoteGgufHeader { digest, bytes }),
                (Ok(()), None) => Err(InventoryError::Integrity(
                    "the GGUF header is empty".to_owned(),
                )),
                (Err(detail), _) => Err(InventoryError::Integrity(detail)),
            }
        })
        .await
    }

    /// Exactly the bytes `range` of the file `path` of `snapshot`, by one range request.
    pub async fn hub_file_range(
        &self,
        snapshot: &HuggingFaceRepositorySnapshot,
        path: &Path,
        range: std::ops::Range<u64>,
    ) -> Result<Vec<u8>, InventoryError> {
        let file = snapshot
            .gguf_files
            .iter()
            .find(|file| file.path == path)
            .ok_or_else(|| {
                InventoryError::NotFound(format!(
                    "{} has no {}",
                    snapshot.repository,
                    path.display()
                ))
            })?;
        let (Ok(start), Ok(end)) = (usize::try_from(range.start), usize::try_from(range.end)) else {
            return Err(InventoryError::Internal(
                "range exceeds the host address range".to_owned(),
            ));
        };
        let token = self.hub_token();
        RemoteRanges::new(
            &self.http,
            token.as_deref(),
            self.client.endpoint(),
            &snapshot.repository,
            &snapshot.commit,
            path,
            file.size_bytes,
        )?
        .read(start, end)
        .await
    }

    /// The cached header of one file of a repository snapshot, readable or not, when it holds
    /// large metadata entries other files of the repository may share: a reference for reading
    /// their headers (see `remote_header`). Nothing is fetched.
    #[must_use]
    pub fn hugging_face_reference_header(
        &self,
        repository: &str,
        commit: &str,
        file: &HuggingFaceRepositoryFile,
    ) -> Option<Vec<u8>> {
        let cached = self.cached_hugging_face_header(repository, commit, file)?;
        let bytes = self.cache.read_header(cached.digest()?)?;
        matches!(
            perchcore_artifacts::gguf::walk(&bytes),
            Ok(perchcore_artifacts::gguf::Walk::Complete(header))
                if header.entries.iter().any(crate::header_cache::shared)
        )
        .then_some(bytes)
    }

    /// Stores a header in the header cache.
    pub(crate) fn write_header(&self, header: &[u8]) -> String {
        self.cache.write_header(header)
    }

    /// Pin the headers installed packages and the release catalog need, as they are now, for
    /// every cache's eviction: at opening and whenever the installed packages change.
    pub(crate) fn pin_headers(&self) {
        self.cache.pin_headers(self.pinned_header_digests());
    }

    /// The headers the header cache never evicts: the release catalog's, and those of every file
    /// of an installed Hugging Face package.
    fn pinned_header_digests(&self) -> BTreeSet<String> {
        let mut pinned = self
            .config
            .catalog_header_digests
            .values()
            .cloned()
            .collect::<BTreeSet<_>>();
        if let Ok(snapshot) = self.installed_packages.read() {
            for record in snapshot.records.values() {
                let package = &record.installed.package;
                let perchcore_service_contracts::models::ModelPackageSource::HuggingFace {
                    repository,
                    revision,
                } = &package.source
                else {
                    continue;
                };
                for file in &package.files {
                    if let Some(digest) = self
                        .cache
                        .read_index::<CachedRemoteGgufHeader>(
                            ModelIndexKind::HuggingFaceGgufHeader,
                            &remote_header_evidence(
                                self.client.endpoint(),
                                repository,
                                revision,
                                &file.path,
                            ),
                        )
                        .and_then(|cached| cached.header.digest().map(ToOwned::to_owned))
                    {
                        pinned.insert(digest);
                    }
                }
            }
        }
        pinned
    }

    /// A local GGUF's facts and classification. Its header is read only when the file changed or
    /// was never classified, and then from the header cache when it holds it; a file read here is
    /// classified from that read.
    pub fn classify_local_gguf(
        &self,
        path: &Path,
        architectures: &crate::candidate_files::RecognizedArchitectures,
    ) -> Result<(crate::gguf::LocalGguf, crate::candidate_files::HeaderClassification), InventoryError>
    {
        let mut classified = None;
        let gguf = crate::inventory::local_gguf_cached(&self.cache, path, |local| {
            self.write_header(&local.header);
            classified = Some(crate::candidate_files::classify(
                &local.directory,
                &local.gguf.inspection,
                architectures,
            ));
        })?;
        let size_bytes = std::fs::metadata(path)
            .map_err(|error| InventoryError::Integrity(format!("{}: {error}", path.display())))?
            .len();
        let evidence = classification_evidence(&gguf.inspection.header_digest, architectures);
        if let Some(classification) = self
            .cache
            .read_index::<crate::candidate_files::HeaderClassification>(
                ModelIndexKind::CandidateClassification,
                &evidence,
            )
        {
            return Ok((gguf, classification.for_file(size_bytes)));
        }
        let classification = match classified {
            Some(classification) => classification,
            None => {
                let header = match self.cache.read_header(&gguf.inspection.header_digest) {
                    Some(header) => header,
                    None => self.local_gguf_header(path)?.1,
                };
                crate::candidate_files::classify_header(header, architectures)?
            }
        };
        self.cache
            .write_index(ModelIndexKind::CandidateClassification, &evidence, &classification);
        Ok((gguf, classification.for_file(size_bytes)))
    }

    /// The header digest and classification of one file of an immutable repository snapshot.
    /// Once classified, a file costs one index read: neither its header nor the network is
    /// touched again.
    pub async fn classify_hugging_face_gguf(
        &self,
        repository: &str,
        commit: &str,
        file: &HuggingFaceRepositoryFile,
        architectures: &crate::candidate_files::RecognizedArchitectures,
        references: &[&[u8]],
    ) -> Result<(String, crate::candidate_files::HeaderClassification), InventoryError> {
        if let Some(classified) =
            self.cached_hugging_face_classification(repository, commit, file, architectures)
        {
            return Ok(classified);
        }
        let header = self
            .hugging_face_gguf_header(repository, commit, file, references)
            .await?;
        let classifier = architectures.clone();
        let classification = perchcore_service_utils::blocking::run(move || {
            crate::candidate_files::classify_header(header.bytes, &classifier)
        })
        .await?;
        self.cache.write_index(
            ModelIndexKind::CandidateClassification,
            &classification_evidence(&header.digest, architectures),
            &classification,
        );
        Ok((header.digest, classification.for_file(file.size_bytes)))
    }

    /// A file's header digest and classification when it was classified before.
    #[must_use]
    pub fn cached_hugging_face_classification(
        &self,
        repository: &str,
        commit: &str,
        file: &HuggingFaceRepositoryFile,
        architectures: &crate::candidate_files::RecognizedArchitectures,
    ) -> Option<(String, crate::candidate_files::HeaderClassification)> {
        let digest = self.cached_hugging_face_header_digest(repository, commit, file)?;
        let classification = self
            .cache
            .read_index::<crate::candidate_files::HeaderClassification>(
                ModelIndexKind::CandidateClassification,
                &classification_evidence(&digest, architectures),
            )?;
        Some((digest, classification.for_file(file.size_bytes)))
    }

    /// The header digest of one readable file of an immutable repository snapshot when its
    /// header was fetched before, without reading the header itself.
    #[must_use]
    pub fn cached_hugging_face_header_digest(
        &self,
        repository: &str,
        commit: &str,
        file: &HuggingFaceRepositoryFile,
    ) -> Option<String> {
        match self.cached_hugging_face_header(repository, commit, file)? {
            CachedRemoteHeader::Read { digest } => Some(digest),
            CachedRemoteHeader::Unreadable { .. } => None,
        }
    }

    fn cached_hugging_face_header(
        &self,
        repository: &str,
        commit: &str,
        file: &HuggingFaceRepositoryFile,
    ) -> Option<CachedRemoteHeader> {
        if let Some(header) = self
            .cache
            .read_index::<CachedRemoteGgufHeader>(
                ModelIndexKind::HuggingFaceGgufHeader,
                &remote_header_evidence(self.client.endpoint(), repository, commit, &file.path),
            )
            .filter(|cached| cached.content == file.content)
            .map(|cached| cached.header)
        {
            return Some(header);
        }
        let sha256 = match &file.content {
            ContentIdentity::Sha256 { value } => Some(value.as_str()),
            _ => None,
        };
        let path_str = file.path.to_string_lossy();
        self.cache
            .lookup_seeded_header(repository, commit, &path_str, sha256)
            .map(|digest| CachedRemoteHeader::Read { digest })
    }

    /// The exact package a repository-snapshot preview describes, identified as the same package
    /// a rescan of its downloaded files produces.
    pub async fn hugging_face_package(
        &self,
        source: &ModelPreviewSource,
        snapshot: &HuggingFaceRepositorySnapshot,
    ) -> Result<(ModelPackage, PreparedPreview), InventoryError> {
        let prepared = self
            .prepare_preview_from_repository_snapshot(source, snapshot)
            .await?;
        let package = crate::package_service::preview_package(&prepared.model)?;
        Ok((package, prepared))
    }

    /// The bytes of a release-catalog package file: its Hub SHA-256 and size, and the header
    /// digest the release catalog records for it, so a copy found anywhere (a folder holds no
    /// Hub SHA-256) is recognised by its header and size as found models recognise it.
    pub(crate) fn catalog_file_content(
        &self,
        sha256: &str,
        size_bytes: u64,
    ) -> crate::DrafterContent {
        crate::DrafterContent {
            header_digest: self.config.catalog_header_digests.get(sha256).cloned(),
            sha256: Some(sha256.to_owned()),
            size_bytes,
        }
    }

    /// Whether an installed package, in any location, another app's included, holds these
    /// drafter bytes.
    #[must_use]
    pub fn has_installed_content(&self, content: &crate::DrafterContent) -> bool {
        self.installed_packages.read().is_ok_and(|snapshot| {
            snapshot
                .records
                .values()
                .any(|record| content.held_by(record))
        })
    }

    /// The installed model, in any location, whose primary weights have these bytes: the `local:`
    /// digest and primary size of a file on disk.
    #[must_use]
    pub fn installed_model_with_content(
        &self,
        local_digest: &str,
        primary_size: u64,
    ) -> Option<ModelId> {
        let snapshot = self.installed_packages.read().ok()?;
        snapshot.records.values().find_map(|record| {
            let primary = record.installed.package.primary_weights()?;
            (primary.size_bytes == primary_size
                && record
                    .primary
                    .as_ref()
                    .and_then(|evidence| evidence.local_digest.as_deref())
                    == Some(local_digest))
            .then(|| record.model_id())
            .flatten()
        })
    }

    /// Whether an installed package, in any location, is exactly `package_id`.
    #[must_use]
    pub fn has_installed_package(
        &self,
        package_id: &perchcore_service_contracts::models::ModelPackageId,
    ) -> bool {
        self.installed_packages.read().is_ok_and(|snapshot| {
            snapshot
                .records
                .values()
                .any(|record| record.installed.package.id == *package_id)
        })
    }
}
