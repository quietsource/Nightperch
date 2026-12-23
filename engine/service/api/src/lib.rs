#![cfg_attr(
    test,
    allow(
        clippy::disallowed_methods,
        reason = "tests start threads of their own; the code they test starts its threads through seismic-threads"
    )
)]

use std::collections::{BTreeMap, BTreeSet};
use std::convert::Infallible;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering};

use axum::extract::{DefaultBodyLimit, Path, Query, Request, State};
use axum::http::StatusCode;
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post, put};
use axum::{Json, Router};
use futures_util::{future::BoxFuture, stream::BoxStream};
use perchcore_service_contracts::bootstrap_protocol::{
    API_VERSION, IcnBinaryIdentity, IcnInstallationDeclaration, IcnParentCommand,
    IcnParentCommandType, IcnStartupRecord, IcnStartupRecordType,
};
use perchcore_service_contracts::models::{
    CandidateInspection, CandidateInspectionEvent, CandidateInspectionProgress,
    CandidateInspectionProgressSink, CandidateInspectionRequest, ContextAttachment,
    ContextCandidatesRequest, ContextCandidatesResponse, ContextChoice, ContextDrafterEffect,
    ContextRungPreview, DrafterCandidatesRequest, DrafterCandidatesResponse, DrafterPruning,
    DrafterWithheldReason, ExploreCatalog, ExploreResponse, FoundSource, LocalModel,
    LocalModelOrigin, LocalModelRemoval, LocalModelState, LocalModels, LocalModelsConfiguration,
    LocalModelsResponse, ModelAssessment, ModelAssessmentDomainSnapshot, ModelAssessmentEntryState,
    ModelAssessmentSubject, ModelAssessments, ModelAssessmentsSnapshot, ModelCandidate,
    ModelCandidates, ModelCapabilities, ModelDownload, ModelDownloadId, ModelDownloads,
    ModelDownloadsResponse, ModelId, ModelInstance, ModelInstanceId, ModelInstancesInvalidation,
    ModelInstancesSnapshot, ModelLoadDevice, ModelLoadPlan, ModelMeshPlacement, ParsedModelId,
    StartModelDownloadRequest, StartModelDownloadResponse, TightFitContext,
};
use perchcore_service_contracts::{
    DeviceSelectionMode, ExecutionBackend, HardwareDeviceController, HardwareDeviceSelection,
    HardwareInterconnect, HardwareMemoryLimits, HardwareMemoryLimitsController, HardwareProvider,
    HardwareSnapshot, HardwareStoreMemoryLimit, HuggingFaceCredential, HuggingFaceModelCatalog, HuggingFaceModelSearchRequest, HuggingFaceModelSearchResults,
    HuggingFaceRepositoryCheck, HuggingFaceRepositoryCheckRequest, HuggingFaceRepositoryRequest,
    HuggingFaceRepositorySnapshot, InventoryError, ModelIdleTimeout, ModelIdleTimeoutController,
    ModelStoreController, ModelStoreLocation, SetHardwareDevicesRequest, SetModelStoreRequest,
};
use serde::{Deserialize, Serialize};
use utoipa::openapi::extensions::Extensions;
use utoipa::openapi::path::Operation;
use utoipa::openapi::schema::{AdditionalProperties, Schema};
use utoipa::openapi::{Components, OpenApi as OpenApiDocument, RefOr};
use utoipa::{OpenApi, PartialSchema, ToSchema};

const CONNECTOR_MAX_OUTPUT_TOKENS: u32 = 32_768;

/// The output a listed model offers harnesses: a quarter of its served context, at most
/// [`CONNECTOR_MAX_OUTPUT_TOKENS`]. Harnesses keep this much of the window free for the reply, so
/// a model served at 32K leaves 24K for the conversation rather than none.
fn connector_max_output_tokens(context_length: u32) -> u32 {
    (context_length / 4).min(CONNECTOR_MAX_OUTPUT_TOKENS)
}

use perchcore_serving::chat::{
    AllowedToolRequest, AllowedToolsChoiceRequest, AllowedToolsModeRequest, AllowedToolsRequest,
    AllowedToolsType, ApplyTemplateRequest, ApplyTemplateResponse, ChatCompletionChoice,
    ChatCompletionChunk, ChatCompletionMessage, ChatCompletionRequest, ChatCompletionResponse,
    ChatCompletionStreamEvent, ChatContentPartRequest, ChatContentRequest, ChatMessageRequest,
    ChatReasoningRequest, ChatToolCallRequest, ChatToolRequest, ChunkChoice, ChunkDelta,
    ChunkFunctionDelta, ChunkToolCall, CompletionFunctionCall, CompletionToolCall,
    FunctionDefinitionRequest, FunctionNameRequest, FunctionToolChoiceRequest, FunctionType,
    GrammarTriggerResponse, ImageUrlRequest, JsonSchemaRequest, NamedFunctionCallRequest,
    ReasoningEffortRequest, ResponseFormatRequest, StopRequest, StreamOptions, Timings,
    ToolChoiceModeRequest, ToolChoiceRequest, Usage,
};
use perchcore_serving::properties::{
    DefaultGenerationSettings, Modalities, PropsResponse, TemplateCapabilitiesResponse,
};
use perchcore_serving::responses::{ResponseCreateRequest, ResponseStreamEvent};
use perchcore_serving::{ApiErrorBody, ErrorResponse};

const STREAM_EXTENSION: &str = "x-perchcore-stream";
static NEXT_HTTP_REQUEST_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone)]
pub struct AppState {
    explore: Option<Arc<dyn ExploreCatalog>>,
    local_models: Option<Arc<dyn LocalModels>>,
    model_assessments: Option<Arc<dyn ModelAssessments>>,
    model_downloads: Option<Arc<dyn ModelDownloads>>,
    model_candidates: Option<Arc<dyn ModelCandidates>>,
    hardware: Option<Arc<dyn HardwareProvider>>,
    hardware_devices: Option<Arc<dyn HardwareDeviceController>>,
    hardware_memory_limits: Option<Arc<dyn HardwareMemoryLimitsController>>,
    model_store: Option<Arc<dyn ModelStoreController>>,
    model_idle_timeout: Option<Arc<dyn ModelIdleTimeoutController>>,
    hugging_face_catalog: Option<Arc<dyn HuggingFaceModelCatalog>>,
    model_controller: Option<Arc<dyn ModelInstanceController>>,
    identity: ServerIdentity,
    authorization: Option<Arc<str>>,
    shutdown: Option<tokio::sync::watch::Receiver<bool>>,
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct OpenAiModel {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub owned_by: &'static str,
    pub name: String,
    pub description: String,
    pub context_length: u32,
    pub architecture: OpenAiModelArchitecture,
    pub supported_parameters: Vec<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<OpenAiModelReasoning>,
    pub top_provider: OpenAiTopProvider,
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct OpenAiModelArchitecture {
    pub input_modalities: Vec<&'static str>,
    pub output_modalities: Vec<&'static str>,
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct OpenAiModelReasoning {
    pub supported_efforts: Vec<String>,
    pub default_effort: String,
    pub default_enabled: bool,
    pub mandatory: bool,
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct OpenAiTopProvider {
    pub context_length: u32,
    pub max_completion_tokens: u32,
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct OpenAiModelsResponse {
    pub object: &'static str,
    pub data: Vec<OpenAiModel>,
}

#[derive(Debug, Clone, Deserialize, ToSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct EnsureModelInstanceRequest {
    pub model_id: ModelId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, ToSchema)]
#[serde(rename_all = "kebab-case")]
pub enum InferenceResourceTopic {
    Hardware,
    LocalModels,
    ModelAssessments,
    Downloads,
    Instances,
}

impl InferenceResourceTopic {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Hardware => "hardware",
            Self::LocalModels => "local-models",
            Self::ModelAssessments => "model-assessments",
            Self::Downloads => "downloads",
            Self::Instances => "instances",
        }
    }

    fn parse(value: &str) -> Option<Self> {
        match value {
            "hardware" => Some(Self::Hardware),
            "local-models" => Some(Self::LocalModels),
            "model-assessments" => Some(Self::ModelAssessments),
            "downloads" => Some(Self::Downloads),
            "instances" => Some(Self::Instances),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct InferenceResourceInvalidation {
    pub topic: InferenceResourceTopic,
    pub revision: u64,
}

#[derive(Debug, Default, Deserialize)]
struct InferenceEventQuery {
    topics: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ServerIdentity {
    pub instance_id: String,
    pub api_version: u32,
    pub native_build: String,
}

impl Default for ServerIdentity {
    fn default() -> Self {
        Self {
            instance_id: "embedded".to_owned(),
            api_version: API_VERSION,
            native_build: "unknown".to_owned(),
        }
    }
}

impl AppState {
    /// Management state with no domain configured; the `with_*` builders configure each.
    pub fn new() -> Self {
        Self {
            explore: None,
            local_models: None,
            model_assessments: None,
            model_downloads: None,
            model_candidates: None,
            hardware: None,
            hardware_devices: None,
            hardware_memory_limits: None,
            model_store: None,
            model_idle_timeout: None,
            hugging_face_catalog: None,
            model_controller: None,
            identity: ServerIdentity::default(),
            authorization: None,
            shutdown: None,
        }
    }

    pub fn with_model_domains(
        mut self,
        explore: Arc<dyn ExploreCatalog>,
        local_models: Arc<dyn LocalModels>,
    ) -> Self {
        self.explore = Some(explore);
        self.local_models = Some(local_models);
        self
    }

    pub fn with_model_assessments(mut self, model_assessments: Arc<dyn ModelAssessments>) -> Self {
        self.model_assessments = Some(model_assessments);
        self
    }

    pub fn with_model_downloads(mut self, model_downloads: Arc<dyn ModelDownloads>) -> Self {
        self.model_downloads = Some(model_downloads);
        self
    }

    pub fn with_model_candidates(mut self, model_candidates: Arc<dyn ModelCandidates>) -> Self {
        self.model_candidates = Some(model_candidates);
        self
    }

    pub fn with_hardware(mut self, hardware: Arc<dyn HardwareProvider>) -> Self {
        self.hardware = Some(hardware);
        self
    }

    pub fn with_hardware_devices(
        mut self,
        hardware_devices: Arc<dyn HardwareDeviceController>,
    ) -> Self {
        self.hardware_devices = Some(hardware_devices);
        self
    }

    pub fn with_hardware_memory_limits(
        mut self,
        hardware_memory_limits: Arc<dyn HardwareMemoryLimitsController>,
    ) -> Self {
        self.hardware_memory_limits = Some(hardware_memory_limits);
        self
    }

    pub fn with_model_store(mut self, model_store: Arc<dyn ModelStoreController>) -> Self {
        self.model_store = Some(model_store);
        self
    }

    pub fn with_model_idle_timeout(
        mut self,
        model_idle_timeout: Arc<dyn ModelIdleTimeoutController>,
    ) -> Self {
        self.model_idle_timeout = Some(model_idle_timeout);
        self
    }

    pub fn with_hugging_face_catalog(mut self, catalog: Arc<dyn HuggingFaceModelCatalog>) -> Self {
        self.hugging_face_catalog = Some(catalog);
        self
    }

    pub fn with_model_controller(mut self, controller: Arc<dyn ModelInstanceController>) -> Self {
        self.model_controller = Some(controller);
        self
    }

    pub fn with_identity(mut self, identity: ServerIdentity) -> Self {
        self.identity = identity;
        self
    }

    pub fn with_authorization(mut self, capability: impl Into<Arc<str>>) -> Self {
        self.authorization = Some(capability.into());
        self
    }
    pub fn with_shutdown(mut self, shutdown: tokio::sync::watch::Receiver<bool>) -> Self {
        self.shutdown = Some(shutdown);
        self
    }
}

/// The service router: management routes plus the engine's protocol routes
/// (`perchcore_serving`), both behind the owner capability.
pub fn app(state: AppState, serving: perchcore_serving::Serving) -> Router {
    let mut protected = Router::new()
        .route("/api/v1/hardware", get(hardware))
        .route(
            "/api/v1/hardware/devices",
            get(get_hardware_devices).put(set_hardware_devices),
        )
        .route(
            "/api/v1/hardware/memory-limits",
            get(get_hardware_memory_limits).put(set_hardware_memory_limits),
        )
        .route(
            "/api/v1/model-store",
            get(get_model_store).put(set_model_store),
        )
        .route(
            "/api/v1/residency/idle-timeout",
            get(get_model_idle_timeout).put(set_model_idle_timeout),
        )
        .route("/api/v1/explore", get(get_explore))
        .route(
            "/api/v1/local-models/configuration",
            get(local_models_configuration).put(configure_local_models),
        )
        .route("/api/v1/local-models", get(local_models))
        .route("/api/v1/local-models/refresh", post(refresh_local_models))
        .route(
            "/api/v1/local-models/{model_id}/files",
            axum::routing::delete(remove_local_model_files),
        )
        .route(
            "/api/v1/local-models/drafters/prune",
            post(prune_local_drafters),
        )
        .route("/api/v1/candidates/inspect", post(inspect_model_candidate))
        .route(
            "/api/v1/candidates/inspect/stream",
            post(stream_model_candidate_inspection),
        )
        .route("/api/v1/candidates/drafters", post(drafter_candidates))
        .route("/api/v1/candidates/contexts", post(context_candidates))
        .route("/api/v1/model-assessments", get(model_assessments))
        .route(
            "/api/v1/model-assessments/candidates",
            post(assess_model_candidate),
        )
        .route(
            "/api/v1/downloads",
            get(model_downloads).post(start_model_download),
        )
        .route(
            "/api/v1/downloads/{download_id}/cancel",
            post(cancel_model_download),
        )
        .route(
            "/api/v1/downloads/{download_id}/pause",
            post(pause_model_download),
        )
        .route(
            "/api/v1/downloads/{download_id}/acknowledge-failure",
            post(acknowledge_model_download_failure),
        )
        .route(
            "/api/v1/models/{model_id}/load-plan",
            post(preview_model_load),
        )
        .route(
            "/api/v1/instances",
            get(model_instances).post(ensure_model_instance),
        )
        .route("/api/v1/instances/{instance_id}", get(model_instance))
        .route("/api/v1/events", get(watch_inference_events))
        .route(
            "/api/v1/instances/{instance_id}/stop",
            post(stop_model_instance),
        )
        .route(
            "/api/v1/sources/hugging-face/search",
            post(search_hugging_face_models),
        )
        .route(
            "/api/v1/sources/hugging-face/check",
            post(check_hugging_face_repository),
        )
        .route(
            "/api/v1/sources/hugging-face/resolve",
            post(resolve_hugging_face_repository),
        )
        .route(
            "/api/v1/sources/hugging-face/credential",
            put(configure_hugging_face_credential),
        )
        .route("/v1/models", get(standard_models))
        .route("/openapi.json", get(serve_openapi))
        .with_state(state.clone())
        .merge(perchcore_serving::router(serving));
    if let Some(capability) = state.authorization.clone() {
        protected = protected.route_layer(middleware::from_fn_with_state(capability, authorize));
    }
    Router::new()
        .route("/health", get(health))
        .with_state(state)
        .merge(protected)
        .layer(DefaultBodyLimit::max(
            perchcore_serving::MAX_HTTP_BODY_BYTES,
        ))
}

/// Whether `headers` present `capability` as their bearer credential, compared without
/// short-circuiting on the first differing byte.
fn carries_capability(capability: &str, headers: &axum::http::HeaderMap) -> bool {
    let expected = format!("Bearer {capability}");
    let supplied = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default();
    supplied.len() == expected.len()
        && supplied
            .bytes()
            .zip(expected.bytes())
            .fold(0_u8, |difference, (left, right)| {
                difference | (left ^ right)
            })
            == 0
}

async fn authorize(State(capability): State<Arc<str>>, request: Request, next: Next) -> Response {
    if carries_capability(&capability, request.headers()) {
        next.run(request).await
    } else {
        (
            StatusCode::UNAUTHORIZED,
            [(axum::http::header::WWW_AUTHENTICATE, "Bearer realm=\"magnitude\"")],
        )
            .into_response()
    }
}

async fn serve_openapi() -> Result<Response, ApiError> {
    static JSON: OnceLock<String> = OnceLock::new();
    let body: &'static str = if let Some(cached) = JSON.get() {
        cached.as_str()
    } else {
        let document = openapi()
            .map_err(|error| ApiError::server(format!("OpenAPI export failed: {error}")))?;
        let serialized = serde_json::to_string(&document)
            .map_err(|error| ApiError::server(format!("OpenAPI export failed: {error}")))?;
        JSON.get_or_init(|| serialized).as_str()
    };
    Ok((
        [(axum::http::header::CONTENT_TYPE, "application/json")],
        body,
    )
        .into_response())
}

async fn shutdown_triggered(shutdown: &mut Option<tokio::sync::watch::Receiver<bool>>) {
    match shutdown {
        Some(receiver) => {
            let _ = receiver.wait_for(|shutdown| *shutdown).await;
        }
        None => std::future::pending().await,
    }
}

fn until_shutdown<S: futures_util::Stream + Send + 'static>(
    stream: S,
    shutdown: Option<tokio::sync::watch::Receiver<bool>>,
) -> impl futures_util::Stream<Item = S::Item> + Send + 'static {
    futures_util::stream::unfold(
        (Box::pin(stream), shutdown),
        |(mut stream, mut shutdown)| async move {
            tokio::select! {
                biased;
                () = shutdown_triggered(&mut shutdown) => None,
                item = futures_util::StreamExt::next(&mut stream) => {
                    item.map(|item| (item, (stream, shutdown)))
                }
            }
        },
    )
}

#[derive(Debug, Serialize, ToSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct HealthResponse {
    status: &'static str,
    ready: bool,
    // The fields below identify the build and instance. They are absent from
    // an answer that did not carry the owner capability: a peer on the LAN
    // sees only that the service is up (see `health`).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schema(nullable = false)]
    version: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schema(nullable = false)]
    api_version: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schema(nullable = false)]
    instance_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schema(nullable = false)]
    native_build: Option<String>,
}

pub trait ModelInstanceController: Send + Sync + 'static {
    fn preview_load(
        &self,
        model_id: String,
    ) -> BoxFuture<'_, Result<ModelLoadPlan, InventoryError>>;
    fn ensure_resident(
        &self,
        model_id: String,
    ) -> BoxFuture<'_, Result<ModelInstance, InventoryError>>;
    fn stop_instance(
        &self,
        instance_id: ModelInstanceId,
    ) -> BoxFuture<'_, Result<(), InventoryError>>;
    fn instances(&self) -> BoxFuture<'_, Result<ModelInstancesSnapshot, InventoryError>>;
    fn watch_instances(&self) -> BoxStream<'static, ModelInstancesInvalidation>;
}

#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    body: ErrorResponse,
}

impl ApiError {
    fn invalid(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            body: ErrorResponse {
                error: ApiErrorBody {
                    message: message.into(),
                    r#type: "invalid_request_error",
                    param: None,
                    code: "invalid_request".to_owned(),
                    retryable: false,
                },
            },
        }
    }

    fn server(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            body: ErrorResponse {
                error: ApiErrorBody {
                    message: message.into(),
                    r#type: "server_error",
                    param: None,
                    code: "backend_error".to_owned(),
                    retryable: true,
                },
            },
        }
    }

    fn from_inventory(error: InventoryError) -> Self {
        let (status, error_type, code, retryable) = match &error {
            InventoryError::InvalidId(_) | InventoryError::InvalidRequest(_) => (
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_request",
                false,
            ),
            InventoryError::NotFound(_) => (
                StatusCode::NOT_FOUND,
                "invalid_request_error",
                "model_not_found",
                false,
            ),
            InventoryError::NotReady(_) => (
                StatusCode::CONFLICT,
                "invalid_request_error",
                "model_not_ready",
                true,
            ),
            InventoryError::Busy(_) => (
                StatusCode::CONFLICT,
                "invalid_request_error",
                "model_busy",
                true,
            ),
            InventoryError::Loaded(_) => (
                StatusCode::CONFLICT,
                "invalid_request_error",
                "model_loaded",
                false,
            ),
            InventoryError::DeletionUnsafe(_) => (
                StatusCode::CONFLICT,
                "invalid_request_error",
                "deletion_unsafe",
                false,
            ),
            InventoryError::Unsupported(_) => (
                StatusCode::CONFLICT,
                "invalid_request_error",
                "operation_unsupported",
                false,
            ),
            InventoryError::Integrity(_) => (
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid_request_error",
                "integrity_failed",
                false,
            ),
            InventoryError::DoesNotFit(_) => (
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid_request_error",
                "model_does_not_fit",
                false,
            ),
            InventoryError::ModelUnsupported { .. } => (
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid_request_error",
                "model_unsupported",
                false,
            ),
            InventoryError::ModelOperation {
                code, retryable, ..
            } => (
                StatusCode::CONFLICT,
                "model_error",
                code.as_str(),
                *retryable,
            ),
            InventoryError::Io(_)
            | InventoryError::Upstream(_)
            | InventoryError::ConcurrentMutation(_)
            | InventoryError::Internal(_) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "inventory_error",
                true,
            ),
        };
        Self {
            status,
            body: ErrorResponse {
                error: ApiErrorBody {
                    message: error.to_string(),
                    r#type: error_type,
                    param: None,
                    code: code.to_owned(),
                    retryable,
                },
            },
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let mut response = (self.status, Json(self.body)).into_response();
        let request_id = format!(
            "req_icn_{}",
            NEXT_HTTP_REQUEST_ID.fetch_add(1, Ordering::Relaxed)
        );
        if let Ok(value) = request_id.parse() {
            response.headers_mut().insert("x-request-id", value);
        }
        response
    }
}

#[utoipa::path(get, path = "/health", operation_id = "health", tag = "system", responses(
    (status = 200, description = "ICN is running", body = HealthResponse)
))]
async fn health(
    State(state): State<AppState>,
    headers: axum::http::HeaderMap,
) -> Json<HealthResponse> {
    // Liveness is public; who is running is not. Without the owner capability
    // (when one is configured) the answer carries no build or instance identity,
    // so a peer on the LAN cannot fingerprint the service. With no capability
    // configured every route is open and there is no boundary to withhold past.
    let identified = state
        .authorization
        .as_deref()
        .is_none_or(|capability| carries_capability(capability, &headers));
    Json(HealthResponse {
        status: "ok",
        ready: true,
        version: identified.then_some(env!("CARGO_PKG_VERSION")),
        api_version: identified.then_some(state.identity.api_version),
        instance_id: identified.then(|| state.identity.instance_id.clone()),
        native_build: identified.then(|| state.identity.native_build.clone()),
    })
}

#[utoipa::path(post, path = "/api/v1/instances", operation_id = "ensureModelInstance", tag = "models",
    request_body(content = EnsureModelInstanceRequest, content_type = "application/json"),
    responses(
        (status = 200, description = "Current ready instance for the model", body = ModelInstance),
        (status = 400, description = "Invalid model identity or request", body = ErrorResponse),
        (status = 404, description = "Model is not installed", body = ErrorResponse),
        (status = 409, description = "Model cannot currently be admitted", body = ErrorResponse),
        (status = 422, description = "Installed model failed integrity validation, does not fit, or the engine cannot run it (`model_unsupported`)", body = ErrorResponse),
        (status = 500, description = "Runtime control unavailable", body = ErrorResponse)
    )
)]
#[tracing::instrument(name = "icn.model_instance.ensure", skip_all, err(Debug))]
async fn ensure_model_instance(
    State(state): State<AppState>,
    Json(request): Json<EnsureModelInstanceRequest>,
) -> Result<Json<ModelInstance>, ApiError> {
    let controller = state
        .model_controller
        .as_ref()
        .ok_or_else(|| ApiError::server("model control is not configured"))?;
    controller
        .ensure_resident(request.model_id.to_string())
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(post, path = "/api/v1/models/{model_id}/load-plan", operation_id = "previewModelLoad", tag = "models",
    params(("model_id" = String, Path, description = "Canonical model ID")),
    responses(
        (status = 200, description = "Plan ICN would select from current admission evidence", body = ModelLoadPlan),
        (status = 400, description = "Configuration cannot be resolved", body = ErrorResponse),
        (status = 404, description = "Model is not installed", body = ErrorResponse),
        (status = 409, description = "Model cannot currently be admitted", body = ErrorResponse),
        (status = 422, description = "Installed model failed integrity validation", body = ErrorResponse),
        (status = 500, description = "Load preview failed", body = ErrorResponse)
    )
)]
#[tracing::instrument(name = "icn.model_load.preview", skip_all, err(Debug))]
async fn preview_model_load(
    State(state): State<AppState>,
    Path(model_id): Path<String>,
) -> Result<Json<ModelLoadPlan>, ApiError> {
    let model_id = model_id
        .parse::<ModelId>()
        .map_err(|error| ApiError::invalid(error.to_string()))?;
    let controller = state
        .model_controller
        .as_ref()
        .ok_or_else(|| ApiError::server("model control is not configured"))?;
    controller
        .preview_load(model_id.to_string())
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(post, path = "/api/v1/instances/{instance_id}/stop", operation_id = "stopModelInstance", tag = "models",
    params(("instance_id" = String, Path, description = "Model instance ID")),
    responses(
        (status = 204, description = "The exact model instance is stopped"),
        (status = 400, description = "Invalid instance identity or request", body = ErrorResponse),
        (status = 404, description = "Model instance not found", body = ErrorResponse),
        (status = 409, description = "Model instance cannot currently be stopped", body = ErrorResponse),
        (status = 500, description = "Model instance stop failed", body = ErrorResponse)
    )
)]
#[tracing::instrument(name = "icn.model_instance.stop", skip_all, err(Debug))]
async fn stop_model_instance(
    State(state): State<AppState>,
    Path(instance_id): Path<String>,
) -> Result<StatusCode, ApiError> {
    let controller = state
        .model_controller
        .as_ref()
        .ok_or_else(|| ApiError::server("model control is not configured"))?;
    controller
        .stop_instance(ModelInstanceId(instance_id))
        .await
        .map(|()| StatusCode::NO_CONTENT)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(get, path = "/api/v1/instances", operation_id = "getModelInstances", tag = "models",
    responses(
        (status = 200, description = "Authoritative native model instances", body = ModelInstancesSnapshot),
        (status = 500, description = "Runtime control unavailable", body = ErrorResponse)
    )
)]
async fn model_instances(
    State(state): State<AppState>,
) -> Result<Json<ModelInstancesSnapshot>, ApiError> {
    let controller = state
        .model_controller
        .as_ref()
        .ok_or_else(|| ApiError::server("model control is not configured"))?;
    controller
        .instances()
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(get, path = "/api/v1/instances/{instance_id}", operation_id = "getModelInstance", tag = "models",
    params(("instance_id" = String, Path, description = "Model instance ID")),
    responses(
        (status = 200, description = "Exact model instance", body = ModelInstance),
        (status = 404, description = "Model instance not found", body = ErrorResponse),
        (status = 500, description = "Runtime control unavailable", body = ErrorResponse)
    )
)]
async fn model_instance(
    State(state): State<AppState>,
    Path(instance_id): Path<String>,
) -> Result<Json<ModelInstance>, ApiError> {
    let controller = state
        .model_controller
        .as_ref()
        .ok_or_else(|| ApiError::server("model control is not configured"))?;
    controller
        .instances()
        .await
        .map_err(ApiError::from_inventory)?
        .instances
        .into_iter()
        .find(|instance| instance.id.0 == instance_id)
        .map(Json)
        .ok_or_else(|| ApiError::from_inventory(InventoryError::NotFound(instance_id)))
}

#[utoipa::path(get, path = "/api/v1/events", operation_id = "watchInferenceEvents", tag = "system",
    params(("topics" = Option<String>, Query, description = "Comma-separated inference resource topics")),
    responses(
        (status = 200, description = "Multiplexed native inference-resource invalidations", body = String, content_type = "text/event-stream"),
        (status = 400, description = "Invalid resource topic filter", body = ErrorResponse),
        (status = 500, description = "Runtime control unavailable", body = ErrorResponse)
    )
)]
async fn watch_inference_events(
    State(state): State<AppState>,
    Query(query): Query<InferenceEventQuery>,
) -> Result<Sse<impl tokio_stream::Stream<Item = Result<Event, Infallible>>>, ApiError> {
    let selected = match query.topics {
        None => None,
        Some(topics) => {
            let values = topics
                .split(',')
                .map(str::trim)
                .filter(|topic| !topic.is_empty())
                .map(str::to_owned)
                .collect::<BTreeSet<_>>();
            if values.is_empty() {
                return Err(ApiError::invalid("topics must name at least one resource"));
            }
            for topic in &values {
                if InferenceResourceTopic::parse(topic).is_none() {
                    return Err(ApiError::invalid(format!(
                        "unknown inference resource topic: {topic}"
                    )));
                }
            }
            Some(values)
        }
    };
    let controller = state
        .model_controller
        .as_ref()
        .ok_or_else(|| ApiError::server("model control is not configured"))?;
    let local = state
        .local_models
        .as_ref()
        .ok_or_else(|| ApiError::server("local models are not configured"))?;
    let downloads = state
        .model_downloads
        .as_ref()
        .ok_or_else(|| ApiError::server("model downloads are not configured"))?;
    let assessments = state
        .model_assessments
        .as_ref()
        .ok_or_else(|| ApiError::server("model assessments are not configured"))?;
    let instance_events =
        futures_util::StreamExt::flat_map(controller.watch_instances(), |event| {
            futures_util::stream::iter(
                [
                    InferenceResourceTopic::Instances,
                    InferenceResourceTopic::Hardware,
                ]
                .map(|topic| InferenceResourceInvalidation {
                    topic,
                    revision: event.revision,
                }),
            )
        });
    let local_events =
        futures_util::StreamExt::map(local.watch_local(), |event| InferenceResourceInvalidation {
            topic: InferenceResourceTopic::LocalModels,
            revision: event.revision,
        });
    let download_events =
        futures_util::StreamExt::map(downloads.watch(), |event| InferenceResourceInvalidation {
            topic: InferenceResourceTopic::Downloads,
            revision: event.revision,
        });
    let assessment_events =
        futures_util::StreamExt::map(assessments.watch(), |event| InferenceResourceInvalidation {
            topic: InferenceResourceTopic::ModelAssessments,
            revision: event.revision,
        });
    let events = futures_util::stream::select(
        futures_util::stream::select(instance_events, local_events),
        futures_util::stream::select(download_events, assessment_events),
    );
    let events = futures_util::StreamExt::filter(events, move |event| {
        std::future::ready(
            selected
                .as_ref()
                .is_none_or(|topics| topics.contains(event.topic.as_str())),
        )
    });
    let framed = tokio_stream::StreamExt::map(events, |invalidation| {
        Ok(Event::default().event("invalidation").data(
            serde_json::to_string(&invalidation).expect("inference invalidation is serializable"),
        ))
    });
    Ok(Sse::new(until_shutdown(framed, state.shutdown)).keep_alive(KeepAlive::default()))
}

#[utoipa::path(get, path = "/api/v1/hardware", operation_id = "getHardware", tag = "system", responses(
    (status = 200, description = "Hardware visible to the pinned ICN process", body = HardwareSnapshot),
    (status = 500, description = "Hardware discovery failed", body = ErrorResponse)
))]
#[tracing::instrument(name = "icn.hardware.snapshot", skip_all, err(Debug))]
async fn hardware(State(state): State<AppState>) -> Result<Json<HardwareSnapshot>, ApiError> {
    let provider = state
        .hardware
        .as_ref()
        .ok_or_else(|| ApiError::server("hardware discovery is not configured"))?;
    provider
        .snapshot()
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(get, path = "/api/v1/hardware/devices", operation_id = "getHardwareDevices", tag = "system", responses(
    (status = 200, description = "Active GPU selection on the inference host", body = HardwareDeviceSelection),
    (status = 500, description = "GPU device control unavailable", body = ErrorResponse)
))]
#[tracing::instrument(name = "icn.hardware.devices.get", skip_all, err(Debug))]
async fn get_hardware_devices(
    State(state): State<AppState>,
) -> Result<Json<HardwareDeviceSelection>, ApiError> {
    let controller = state
        .hardware_devices
        .as_ref()
        .ok_or_else(|| ApiError::server("GPU device selection is not configured"))?;
    controller
        .current()
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(put, path = "/api/v1/hardware/devices", operation_id = "setHardwareDevices", tag = "system",
    request_body = SetHardwareDevicesRequest,
    responses(
        (status = 200, description = "Updated active GPU selection without restarting", body = HardwareDeviceSelection),
        (status = 400, description = "Invalid GPU selection", body = ErrorResponse),
        (status = 409, description = "Cannot switch GPU selection right now", body = ErrorResponse),
        (status = 500, description = "Failed to switch GPU selection", body = ErrorResponse)
    )
)]
#[tracing::instrument(name = "icn.hardware.devices.set", skip_all, err(Debug))]
async fn set_hardware_devices(
    State(state): State<AppState>,
    Json(request): Json<SetHardwareDevicesRequest>,
) -> Result<Json<HardwareDeviceSelection>, ApiError> {
    let controller = state
        .hardware_devices
        .as_ref()
        .ok_or_else(|| ApiError::server("GPU device selection is not configured"))?;
    controller
        .set_devices(request)
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(get, path = "/api/v1/hardware/memory-limits", operation_id = "getHardwareMemoryLimits", tag = "system", responses(
    (status = 200, description = "Active RAM and VRAM memory limits on the inference host", body = HardwareMemoryLimits),
    (status = 500, description = "Memory limits control unavailable", body = ErrorResponse)
))]
#[tracing::instrument(name = "icn.hardware.memory_limits.get", skip_all, err(Debug))]
async fn get_hardware_memory_limits(
    State(state): State<AppState>,
) -> Result<Json<HardwareMemoryLimits>, ApiError> {
    let controller = state
        .hardware_memory_limits
        .as_ref()
        .ok_or_else(|| ApiError::server("memory limits control is not configured"))?;
    controller
        .current()
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(put, path = "/api/v1/hardware/memory-limits", operation_id = "setHardwareMemoryLimits", tag = "system",
    request_body = HardwareMemoryLimits,
    responses(
        (status = 200, description = "Updated RAM and VRAM memory limits without restarting", body = HardwareMemoryLimits),
        (status = 400, description = "Invalid memory limits", body = ErrorResponse),
        (status = 409, description = "Cannot update memory limits right now", body = ErrorResponse),
        (status = 500, description = "Failed to update memory limits", body = ErrorResponse)
    )
)]
#[tracing::instrument(name = "icn.hardware.memory_limits.set", skip_all, err(Debug))]
async fn set_hardware_memory_limits(
    State(state): State<AppState>,
    Json(request): Json<HardwareMemoryLimits>,
) -> Result<Json<HardwareMemoryLimits>, ApiError> {
    let controller = state
        .hardware_memory_limits
        .as_ref()
        .ok_or_else(|| ApiError::server("memory limits control is not configured"))?;
    controller
        .set_memory_limits(request)
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(get, path = "/api/v1/model-store", operation_id = "getModelStore", tag = "system", responses(
    (status = 200, description = "Active PerchCore-owned model store root", body = ModelStoreLocation),
    (status = 500, description = "Model store control unavailable", body = ErrorResponse)
))]
#[tracing::instrument(name = "icn.model_store.get", skip_all, err(Debug))]
async fn get_model_store(
    State(state): State<AppState>,
) -> Result<Json<ModelStoreLocation>, ApiError> {
    let controller = state
        .model_store
        .as_ref()
        .ok_or_else(|| ApiError::server("model store control is not configured"))?;
    controller
        .current()
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(put, path = "/api/v1/model-store", operation_id = "setModelStore", tag = "system",
    request_body = SetModelStoreRequest,
    responses(
        (status = 200, description = "Switched PerchCore-owned model store root without restarting", body = ModelStoreLocation),
        (status = 400, description = "Invalid model store path", body = ErrorResponse),
        (status = 409, description = "Cannot switch model store while a model is loaded or downloading", body = ErrorResponse),
        (status = 500, description = "Failed to switch model store", body = ErrorResponse)
    )
)]
#[tracing::instrument(name = "icn.model_store.set", skip_all, err(Debug))]
async fn set_model_store(
    State(state): State<AppState>,
    Json(request): Json<SetModelStoreRequest>,
) -> Result<Json<ModelStoreLocation>, ApiError> {
    let controller = state
        .model_store
        .as_ref()
        .ok_or_else(|| ApiError::server("model store control is not configured"))?;
    controller
        .set_root(request)
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(get, path = "/api/v1/residency/idle-timeout", operation_id = "getModelIdleTimeout", tag = "system", responses(
    (status = 200, description = "Active idle-unload timeout for resident models", body = ModelIdleTimeout),
    (status = 500, description = "Idle-unload timeout control unavailable", body = ErrorResponse)
))]
#[tracing::instrument(name = "icn.residency.idle_timeout.get", skip_all, err(Debug))]
async fn get_model_idle_timeout(
    State(state): State<AppState>,
) -> Result<Json<ModelIdleTimeout>, ApiError> {
    let controller = state
        .model_idle_timeout
        .as_ref()
        .ok_or_else(|| ApiError::server("model idle timeout control is not configured"))?;
    controller
        .current()
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(put, path = "/api/v1/residency/idle-timeout", operation_id = "setModelIdleTimeout", tag = "system",
    request_body = ModelIdleTimeout,
    responses(
        (status = 200, description = "Updated idle-unload timeout for resident models without restarting", body = ModelIdleTimeout),
        (status = 400, description = "Invalid idle-unload timeout", body = ErrorResponse),
        (status = 500, description = "Failed to update idle-unload timeout", body = ErrorResponse)
    )
)]
#[tracing::instrument(name = "icn.residency.idle_timeout.set", skip_all, err(Debug))]
async fn set_model_idle_timeout(
    State(state): State<AppState>,
    Json(request): Json<ModelIdleTimeout>,
) -> Result<Json<ModelIdleTimeout>, ApiError> {
    let controller = state
        .model_idle_timeout
        .as_ref()
        .ok_or_else(|| ApiError::server("model idle timeout control is not configured"))?;
    controller
        .set_idle_timeout(request)
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(post, path = "/api/v1/sources/hugging-face/search", operation_id = "searchHuggingFaceModels", tag = "hugging-face",
    request_body(content = HuggingFaceModelSearchRequest, content_type = "application/json"),
    responses(
        (status = 200, description = "Live Hugging Face GGUF model search", body = HuggingFaceModelSearchResults),
        (status = 400, description = "Invalid search request", body = ErrorResponse),
        (status = 404, description = "Repository or revision not found", body = ErrorResponse),
        (status = 409, description = "The operation conflicts with the model's current state", body = ErrorResponse),
        (status = 422, description = "The repository's metadata or a file's header is invalid", body = ErrorResponse),
        (status = 500, description = "Hugging Face search failed", body = ErrorResponse)
    )
)]
#[tracing::instrument(name = "icn.hugging_face.search", skip_all, err(Debug))]
async fn search_hugging_face_models(
    State(state): State<AppState>,
    Json(request): Json<HuggingFaceModelSearchRequest>,
) -> Result<Json<HuggingFaceModelSearchResults>, ApiError> {
    let catalog = state
        .hugging_face_catalog
        .as_ref()
        .ok_or_else(|| ApiError::server("Hugging Face discovery is not configured"))?;
    catalog
        .search(request)
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(post, path = "/api/v1/sources/hugging-face/check", operation_id = "checkHuggingFaceRepository", tag = "hugging-face",
    request_body(content = HuggingFaceRepositoryCheckRequest, content_type = "application/json"),
    responses(
        (status = 200, description = "What a listed repository holds on this machine", body = HuggingFaceRepositoryCheck),
        (status = 400, description = "Invalid check request", body = ErrorResponse),
        (status = 404, description = "Repository or revision not found", body = ErrorResponse),
        (status = 409, description = "The operation conflicts with the model's current state", body = ErrorResponse),
        (status = 422, description = "The repository's metadata or a file's header is invalid", body = ErrorResponse),
        (status = 500, description = "The check failed", body = ErrorResponse)
    )
)]
#[tracing::instrument(name = "icn.hugging_face.check", skip_all, err(Debug))]
async fn check_hugging_face_repository(
    State(state): State<AppState>,
    Json(request): Json<HuggingFaceRepositoryCheckRequest>,
) -> Result<Json<HuggingFaceRepositoryCheck>, ApiError> {
    let catalog = state
        .hugging_face_catalog
        .as_ref()
        .ok_or_else(|| ApiError::server("Hugging Face discovery is not configured"))?;
    catalog
        .check(request)
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(post, path = "/api/v1/sources/hugging-face/resolve", operation_id = "resolveHuggingFaceRepository", tag = "hugging-face",
    request_body(content = HuggingFaceRepositoryRequest, content_type = "application/json"),
    responses(
        (status = 200, description = "Immutable snapshot of the requested live Hugging Face repository", body = HuggingFaceRepositorySnapshot),
        (status = 400, description = "Invalid repository request", body = ErrorResponse),
        (status = 404, description = "Repository or revision not found", body = ErrorResponse),
        (status = 409, description = "The operation conflicts with the model's current state", body = ErrorResponse),
        (status = 422, description = "The repository's metadata or a file's header is invalid", body = ErrorResponse),
        (status = 500, description = "Hugging Face resolution failed", body = ErrorResponse)
    )
)]
#[tracing::instrument(name = "icn.hugging_face.resolve", skip_all, err(Debug))]
async fn resolve_hugging_face_repository(
    State(state): State<AppState>,
    Json(request): Json<HuggingFaceRepositoryRequest>,
) -> Result<Json<HuggingFaceRepositorySnapshot>, ApiError> {
    let catalog = state
        .hugging_face_catalog
        .as_ref()
        .ok_or_else(|| ApiError::server("Hugging Face discovery is not configured"))?;
    catalog
        .resolve(request)
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(put, path = "/api/v1/sources/hugging-face/credential", operation_id = "configureHuggingFaceCredential", tag = "hugging-face",
    request_body(content = HuggingFaceCredential, content_type = "application/json"),
    responses(
        (status = 204, description = "Later Hub requests present this token, or none when it is absent. The token is write-only: no response returns it"),
        (status = 400, description = "Empty token", body = ErrorResponse),
        (status = 500, description = "The credential could not be applied", body = ErrorResponse)
    )
)]
#[tracing::instrument(name = "icn.hugging_face.configure_credential", skip_all, err(Debug))]
async fn configure_hugging_face_credential(
    State(state): State<AppState>,
    Json(credential): Json<HuggingFaceCredential>,
) -> Result<StatusCode, ApiError> {
    let catalog = state
        .hugging_face_catalog
        .as_ref()
        .ok_or_else(|| ApiError::server("Hugging Face discovery is not configured"))?;
    if credential
        .token
        .as_deref()
        .is_some_and(|token| token.trim().is_empty())
    {
        return Err(ApiError::invalid("a Hugging Face token must not be empty"));
    }
    catalog
        .configure_credential(credential)
        .await
        .map(|()| StatusCode::NO_CONTENT)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(get, path = "/api/v1/explore", operation_id = "getExplore", tag = "explore",
    responses(
        (status = 200, description = "Read-only Explore overlay: curated models, families, and legacy alias maps", body = ExploreResponse),
        (status = 500, description = "Explore feed unavailable", body = ErrorResponse)
    )
)]
async fn get_explore(State(state): State<AppState>) -> Result<Json<ExploreResponse>, ApiError> {
    state
        .explore
        .as_ref()
        .ok_or_else(|| ApiError::server("explore catalog is not configured"))?
        .explore()
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

fn local_models_domain(state: &AppState) -> Result<&Arc<dyn LocalModels>, ApiError> {
    state
        .local_models
        .as_ref()
        .ok_or_else(|| ApiError::server("local models are not configured"))
}

fn model_candidates_domain(state: &AppState) -> Result<&Arc<dyn ModelCandidates>, ApiError> {
    state
        .model_candidates
        .as_ref()
        .ok_or_else(|| ApiError::server("model candidates are not configured"))
}

fn model_downloads_domain(state: &AppState) -> Result<&Arc<dyn ModelDownloads>, ApiError> {
    state
        .model_downloads
        .as_ref()
        .ok_or_else(|| ApiError::server("model downloads are not configured"))
}

#[utoipa::path(get, path = "/api/v1/local-models/configuration", operation_id = "getLocalModelsConfiguration", tag = "local-models",
    responses(
        (status = 200, description = "The active local-models configuration", body = LocalModelsConfiguration),
        (status = 500, description = "Local models unavailable", body = ErrorResponse)
    )
)]
async fn local_models_configuration(
    State(state): State<AppState>,
) -> Result<Json<LocalModelsConfiguration>, ApiError> {
    local_models_domain(&state)?
        .configuration()
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(put, path = "/api/v1/local-models/configuration", operation_id = "configureLocalModels", tag = "local-models",
    request_body(content = LocalModelsConfiguration, content_type = "application/json"),
    responses(
        (status = 200, description = "The applied local-models configuration; applying the same snapshot again changes nothing", body = LocalModelsConfiguration),
        (status = 400, description = "Invalid configuration", body = ErrorResponse),
        (status = 500, description = "Configuration could not be applied", body = ErrorResponse)
    )
)]
#[tracing::instrument(name = "icn.local_models.configure", skip_all, err(Debug))]
async fn configure_local_models(
    State(state): State<AppState>,
    Json(configuration): Json<LocalModelsConfiguration>,
) -> Result<Json<LocalModelsConfiguration>, ApiError> {
    local_models_domain(&state)?
        .configure(configuration)
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(get, path = "/api/v1/local-models", operation_id = "listLocalModels", tag = "local-models",
    responses(
        (status = 200, description = "Custom models on this computer, and the ones the engine cannot run", body = LocalModelsResponse),
        (status = 500, description = "Local models unavailable", body = ErrorResponse)
    )
)]
async fn local_models(
    State(state): State<AppState>,
) -> Result<Json<LocalModelsResponse>, ApiError> {
    local_models_domain(&state)?
        .list_local()
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(post, path = "/api/v1/local-models/refresh", operation_id = "refreshLocalModels", tag = "local-models",
    responses(
        (status = 200, description = "Local models after a rescan of every enabled root", body = LocalModelsResponse),
        (status = 500, description = "Rescan failed", body = ErrorResponse)
    )
)]
async fn refresh_local_models(
    State(state): State<AppState>,
) -> Result<Json<LocalModelsResponse>, ApiError> {
    local_models_domain(&state)?
        .refresh_local()
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(delete, path = "/api/v1/local-models/{model_id}/files", operation_id = "removeLocalModelFiles", tag = "local-models",
    params(("model_id" = String, Path, description = "Canonical custom model ID of an added model")),
    responses(
        (status = 200, description = "PerchCore's copy of the added model was removed; files in other locations are never touched", body = LocalModelRemoval),
        (status = 400, description = "Not a custom model ID", body = ErrorResponse),
        (status = 404, description = "Custom model not found", body = ErrorResponse),
        (status = 409, description = "The model is not an added model, so its files are never removed", body = ErrorResponse),
        (status = 500, description = "Removal failed", body = ErrorResponse)
    )
)]
async fn remove_local_model_files(
    State(state): State<AppState>,
    Path(model_id): Path<String>,
) -> Result<Json<LocalModelRemoval>, ApiError> {
    let model_id = model_id
        .parse::<ModelId>()
        .map_err(|error| ApiError::invalid(error.to_string()))?;
    local_models_domain(&state)?
        .remove_local(&model_id)
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(post, path = "/api/v1/local-models/drafters/prune", operation_id = "pruneLocalDrafters", tag = "local-models",
    responses(
        (status = 200, description = "PerchCore-owned drafter packages no model uses were removed; drafters in other locations are never touched", body = DrafterPruning),
        (status = 500, description = "Removal failed", body = ErrorResponse)
    )
)]
#[tracing::instrument(name = "icn.local_models.prune_drafters", skip_all, err(Debug))]
async fn prune_local_drafters(
    State(state): State<AppState>,
) -> Result<Json<DrafterPruning>, ApiError> {
    local_models_domain(&state)?
        .prune_drafters()
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(post, path = "/api/v1/candidates/inspect", operation_id = "inspectModelCandidate", tag = "candidates",
    request_body(content = CandidateInspectionRequest, content_type = "application/json"),
    responses(
        (status = 200, description = "Every version of the candidate with the engine's verdict", body = CandidateInspection),
        (status = 400, description = "Invalid candidate", body = ErrorResponse),
        (status = 404, description = "Repository, revision or file not found", body = ErrorResponse),
        (status = 409, description = "The operation conflicts with the model's current state", body = ErrorResponse),
        (status = 422, description = "The repository's metadata or a file's header is invalid", body = ErrorResponse),
        (status = 500, description = "Inspection failed", body = ErrorResponse)
    )
)]
#[tracing::instrument(name = "icn.candidates.inspect", skip_all, err(Debug))]
async fn inspect_model_candidate(
    State(state): State<AppState>,
    Json(request): Json<CandidateInspectionRequest>,
) -> Result<Json<CandidateInspection>, ApiError> {
    model_candidates_domain(&state)?
        .inspect(request)
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(post, path = "/api/v1/candidates/inspect/stream", operation_id = "streamModelCandidateInspection", tag = "candidates",
    request_body(content = CandidateInspectionRequest, content_type = "application/json"),
    responses(
        (status = 200, description = "The inspection's progress in order, then the inspection; a failure after the first event is an `error` event", body = String, content_type = "text/event-stream"),
        (status = 400, description = "Invalid candidate", body = ErrorResponse),
        (status = 404, description = "Repository, revision or file not found", body = ErrorResponse),
        (status = 409, description = "The operation conflicts with the model's current state", body = ErrorResponse),
        (status = 422, description = "The repository's metadata or a file's header is invalid", body = ErrorResponse),
        (status = 500, description = "Inspection failed", body = ErrorResponse)
    )
)]
#[tracing::instrument(name = "icn.candidates.inspect_stream", skip_all, err(Debug))]
async fn stream_model_candidate_inspection(
    State(state): State<AppState>,
    Json(request): Json<CandidateInspectionRequest>,
) -> Result<Sse<impl tokio_stream::Stream<Item = Result<Event, Infallible>>>, ApiError> {
    let candidates = Arc::clone(model_candidates_domain(&state)?);
    let mut shutdown = state.shutdown;
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let progress = CandidateInspectionProgressSink::new(move |progress| {
        let _ = sender.send(progress);
    });
    let mut inspection: BoxFuture<'static, Result<CandidateInspection, InventoryError>> =
        Box::pin(async move { candidates.inspect_with_progress(request, progress).await });
    // A failure before the first progress (a repository or revision that can't be resolved) is
    // the response's own status, as the request/response inspection reports it.
    let stage = tokio::select! {
        biased;
        () = shutdown_triggered(&mut shutdown) => InspectionStage::Done,
        Some(progress) = receiver.recv() => InspectionStage::Running { first: Some(progress), receiver, inspection },
        result = &mut inspection => match receiver.try_recv() {
            Ok(progress) => InspectionStage::Draining { first: Some(progress), receiver, result },
            Err(_) => match result {
                Ok(inspection) => InspectionStage::Draining { first: None, receiver, result: Ok(inspection) },
                Err(error) => return Err(ApiError::from_inventory(error)),
            },
        },
    };
    let events = futures_util::stream::unfold(stage, |stage| async move {
        match stage {
            InspectionStage::Running {
                first: Some(progress),
                receiver,
                inspection,
            } => Some((
                progress_event(progress),
                InspectionStage::Running {
                    first: None,
                    receiver,
                    inspection,
                },
            )),
            InspectionStage::Running {
                first: None,
                mut receiver,
                mut inspection,
            } => tokio::select! {
                biased;
                Some(progress) = receiver.recv() => Some((
                    progress_event(progress),
                    InspectionStage::Running { first: None, receiver, inspection },
                )),
                result = &mut inspection => {
                    // Progress reported in the same poll that finished the inspection comes first.
                    let first = receiver.try_recv().ok();
                    match first {
                        Some(progress) => Some((
                            progress_event(progress),
                            InspectionStage::Draining { first: None, receiver, result },
                        )),
                        None => Some((inspection_outcome_event(result), InspectionStage::Done)),
                    }
                },
            },
            InspectionStage::Draining {
                first,
                mut receiver,
                result,
            } => match first.or_else(|| receiver.try_recv().ok()) {
                Some(progress) => Some((
                    progress_event(progress),
                    InspectionStage::Draining {
                        first: None,
                        receiver,
                        result,
                    },
                )),
                None => Some((inspection_outcome_event(result), InspectionStage::Done)),
            },
            InspectionStage::Done => None,
        }
    });
    Ok(Sse::new(until_shutdown(events, shutdown)).keep_alive(KeepAlive::default()))
}

/// The stream's progress through an inspection: running, then any progress still buffered once
/// it finished, then its outcome.
enum InspectionStage {
    Running {
        first: Option<CandidateInspectionProgress>,
        receiver: tokio::sync::mpsc::UnboundedReceiver<CandidateInspectionProgress>,
        inspection: BoxFuture<'static, Result<CandidateInspection, InventoryError>>,
    },
    Draining {
        first: Option<CandidateInspectionProgress>,
        receiver: tokio::sync::mpsc::UnboundedReceiver<CandidateInspectionProgress>,
        result: Result<CandidateInspection, InventoryError>,
    },
    Done,
}

fn progress_event(progress: CandidateInspectionProgress) -> Result<Event, Infallible> {
    Ok(Event::default().data(
        serde_json::to_string(&CandidateInspectionEvent::Progress { progress })
            .expect("inspection progress is serializable"),
    ))
}

/// The inspection, or its failure as an `error` event carrying the error the request/response
/// inspection would have returned.
fn inspection_outcome_event(
    result: Result<CandidateInspection, InventoryError>,
) -> Result<Event, Infallible> {
    Ok(match result {
        Ok(inspection) => Event::default().data(
            serde_json::to_string(&CandidateInspectionEvent::Inspected { inspection })
                .expect("inspection is serializable"),
        ),
        Err(error) => Event::default().event("error").data(
            serde_json::to_string(&ApiError::from_inventory(error).body)
                .expect("error response is serializable"),
        ),
    })
}

#[utoipa::path(post, path = "/api/v1/candidates/drafters", operation_id = "listDrafterCandidates", tag = "candidates",
    request_body(content = DrafterCandidatesRequest, content_type = "application/json"),
    responses(
        (status = 200, description = "Drafter candidates for the target, in category order", body = DrafterCandidatesResponse),
        (status = 400, description = "Invalid target", body = ErrorResponse),
        (status = 404, description = "Target not found", body = ErrorResponse),
        (status = 409, description = "The operation conflicts with the model's current state", body = ErrorResponse),
        (status = 422, description = "The repository's metadata or a file's header is invalid", body = ErrorResponse),
        (status = 500, description = "Enumeration failed", body = ErrorResponse)
    )
)]
#[tracing::instrument(name = "icn.candidates.drafters", skip_all, err(Debug))]
async fn drafter_candidates(
    State(state): State<AppState>,
    Json(request): Json<DrafterCandidatesRequest>,
) -> Result<Json<DrafterCandidatesResponse>, ApiError> {
    model_candidates_domain(&state)?
        .drafters(request)
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(post, path = "/api/v1/candidates/contexts", operation_id = "listContextCandidates", tag = "candidates",
    request_body(content = ContextCandidatesRequest, content_type = "application/json"),
    responses(
        (status = 200, description = "Context rungs for the target, assessed from its native limit down to 4K", body = ContextCandidatesResponse),
        (status = 400, description = "Invalid target", body = ErrorResponse),
        (status = 404, description = "Target not found", body = ErrorResponse),
        (status = 409, description = "The operation conflicts with the model's current state", body = ErrorResponse),
        (status = 422, description = "The repository's metadata or a file's header is invalid", body = ErrorResponse),
        (status = 500, description = "Context rung assessment failed", body = ErrorResponse)
    )
)]
#[tracing::instrument(name = "icn.candidates.contexts", skip_all, err(Debug))]
async fn context_candidates(
    State(state): State<AppState>,
    Json(request): Json<ContextCandidatesRequest>,
) -> Result<Json<ContextCandidatesResponse>, ApiError> {
    model_candidates_domain(&state)?
        .contexts(request)
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(post, path = "/api/v1/model-assessments/candidates", operation_id = "assessModelCandidate", tag = "models",
    request_body(content = ModelCandidate, content_type = "application/json"),
    responses(
        (status = 200, description = "The engine's header-only verdict for the candidate", body = ModelAssessment),
        (status = 400, description = "Invalid candidate", body = ErrorResponse),
        (status = 404, description = "Candidate file not found", body = ErrorResponse),
        (status = 409, description = "The operation conflicts with the model's current state", body = ErrorResponse),
        (status = 422, description = "The repository's metadata or a file's header is invalid", body = ErrorResponse),
        (status = 500, description = "Assessment failed", body = ErrorResponse)
    )
)]
#[tracing::instrument(name = "icn.candidates.assess", skip_all, err(Debug))]
async fn assess_model_candidate(
    State(state): State<AppState>,
    Json(candidate): Json<ModelCandidate>,
) -> Result<Json<ModelAssessment>, ApiError> {
    model_candidates_domain(&state)?
        .assess_candidate(candidate)
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(get, path = "/api/v1/downloads", operation_id = "listModelDownloads", tag = "downloads",
    responses(
        (status = 200, description = "Model bundle downloads", body = ModelDownloadsResponse),
        (status = 500, description = "Downloads unavailable", body = ErrorResponse)
    )
)]
async fn model_downloads(
    State(state): State<AppState>,
) -> Result<Json<ModelDownloadsResponse>, ApiError> {
    model_downloads_domain(&state)?
        .list()
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(post, path = "/api/v1/downloads", operation_id = "startModelDownload", tag = "downloads",
    request_body(content = StartModelDownloadRequest, content_type = "application/json"),
    responses(
        (status = 200, description = "The admitted download, absent when the bundle is already installed", body = StartModelDownloadResponse),
        (status = 400, description = "Invalid bundle", body = ErrorResponse),
        (status = 409, description = "Download cannot be admitted", body = ErrorResponse),
        (status = 500, description = "Download failed to start", body = ErrorResponse)
    )
)]
#[tracing::instrument(name = "icn.downloads.start", skip_all, err(Debug))]
async fn start_model_download(
    State(state): State<AppState>,
    Json(request): Json<StartModelDownloadRequest>,
) -> Result<Json<StartModelDownloadResponse>, ApiError> {
    model_downloads_domain(&state)?
        .start(request)
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(post, path = "/api/v1/downloads/{download_id}/cancel", operation_id = "cancelModelDownload", tag = "downloads",
    params(("download_id" = String, Path, description = "Model download ID")),
    responses(
        (status = 200, description = "The cancelled download", body = ModelDownload),
        (status = 404, description = "Download not found", body = ErrorResponse),
        (status = 500, description = "Cancellation failed", body = ErrorResponse)
    )
)]
async fn cancel_model_download(
    State(state): State<AppState>,
    Path(download_id): Path<String>,
) -> Result<Json<ModelDownload>, ApiError> {
    model_downloads_domain(&state)?
        .cancel(&ModelDownloadId(download_id))
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(post, path = "/api/v1/downloads/{download_id}/pause", operation_id = "pauseModelDownload", tag = "downloads",
    params(("download_id" = String, Path, description = "Model download ID")),
    responses(
        (status = 200, description = "The paused download", body = ModelDownload),
        (status = 404, description = "Download not found", body = ErrorResponse),
        (status = 500, description = "Pausing failed", body = ErrorResponse)
    )
)]
async fn pause_model_download(
    State(state): State<AppState>,
    Path(download_id): Path<String>,
) -> Result<Json<ModelDownload>, ApiError> {
    model_downloads_domain(&state)?
        .pause(&ModelDownloadId(download_id))
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(post, path = "/api/v1/downloads/{download_id}/acknowledge-failure", operation_id = "acknowledgeModelDownloadFailure", tag = "downloads",
    params(("download_id" = String, Path, description = "Model download ID")),
    responses(
        (status = 200, description = "The download with its failure acknowledged", body = ModelDownload),
        (status = 404, description = "Download not found", body = ErrorResponse),
        (status = 409, description = "Download has not failed", body = ErrorResponse),
        (status = 500, description = "Acknowledgement failed", body = ErrorResponse)
    )
)]
async fn acknowledge_model_download_failure(
    State(state): State<AppState>,
    Path(download_id): Path<String>,
) -> Result<Json<ModelDownload>, ApiError> {
    model_downloads_domain(&state)?
        .acknowledge_failure(&ModelDownloadId(download_id))
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(get, path = "/api/v1/model-assessments", operation_id = "getModelAssessments", tag = "models",
    responses((status = 200, description = "Current automatic model-assessment pool", body = ModelAssessmentsSnapshot))
)]
async fn model_assessments(
    State(state): State<AppState>,
) -> Result<Json<ModelAssessmentsSnapshot>, ApiError> {
    state
        .model_assessments
        .as_ref()
        .ok_or_else(|| ApiError::server("model assessments are not configured"))?
        .snapshot()
        .await
        .map(Json)
        .map_err(ApiError::from_inventory)
}

#[utoipa::path(get, path = "/v1/models", operation_id = "listServableModels", tag = "inference",
    responses(
        (status = 200, description = "Installed models available for inference", body = OpenAiModelsResponse),
        (status = 500, description = "Model discovery failed", body = ErrorResponse)
    )
)]
#[tracing::instrument(name = "icn.inference.models.list", skip_all, err(Debug))]
async fn standard_models(
    State(state): State<AppState>,
) -> Result<Json<OpenAiModelsResponse>, ApiError> {
    let explore_by_id = match &state.explore {
        Some(explore) => explore
            .explore()
            .await
            .map_err(ApiError::from_inventory)?
            .models
            .into_iter()
            .map(|model| (model.id.clone(), model))
            .collect::<BTreeMap<_, _>>(),
        None => BTreeMap::new(),
    };
    let local = local_models_domain(&state)?
        .list_local()
        .await
        .map_err(ApiError::from_inventory)?;
    let assessment_snapshot = state
        .model_assessments
        .as_ref()
        .ok_or_else(|| ApiError::server("model assessments are not configured"))?
        .snapshot()
        .await
        .map_err(ApiError::from_inventory)?;
    let offered = offered_models(&assessment_snapshot);
    let data = local
        .models
        .into_iter()
        .filter_map(|model| {
            let LocalModelState::Ready { .. } = &model.state else {
                return None;
            };
            let offered = offered.get(&ModelAssessmentSubject {
                model_id: model.model_id.clone(),
            })?;
            let (owned_by, name, description) = match explore_by_id.get(&model.model_id) {
                Some(explore) => (
                    "magnitude",
                    format!("{} ({})", explore.display_name, explore.variant_label),
                    explore.description.clone(),
                ),
                None => {
                    let (owned_by, description) = local_model_source(&model);
                    (owned_by, model.display_name, description)
                }
            };
            open_ai_model(
                model.model_id.to_string(),
                owned_by,
                name,
                description,
                offered.served.context_length,
                offered.capabilities.clone(),
            )
        })
        .collect();
    Ok(Json(OpenAiModelsResponse {
        object: "list",
        data,
    }))
}

/// The `owned_by` label and description of a local model, which name where its files came from.
fn local_model_source(model: &LocalModel) -> (&'static str, String) {
    let repository = match model.model_id.parsed() {
        ParsedModelId::HuggingFace { repository_id, .. } => Some(repository_id),
        ParsedModelId::Local { .. } => None,
    };
    let from = |label: &str| match &repository {
        Some(repository) => format!("{label} ({repository})", repository = repository.as_str()),
        None => label.to_owned(),
    };
    match &model.origin {
        LocalModelOrigin::Added { repository, .. } => (
            "huggingface",
            format!("Added from Hugging Face ({})", repository.as_str()),
        ),
        LocalModelOrigin::Found { source } => match source {
            FoundSource::HuggingFaceCache => {
                ("huggingface-cache", from("Found in the Hugging Face cache"))
            }
            FoundSource::LmStudio => ("lm-studio", from("Found in LM Studio")),
            FoundSource::LlamaCpp => ("llama-cpp", from("Found in the llama.cpp cache")),
            FoundSource::Ollama => ("ollama", from("Found in Ollama")),
            FoundSource::Folder { path } => ("folder", format!("Found in {}", path.display())),
        },
    }
}

/// What an offered model serves: its capabilities, at the context it is served at.
struct OfferedModel {
    capabilities: ModelCapabilities,
    served: perchcore_service_contracts::models::ServingProfile,
}

/// Every offered model: one whose assessment is `Fits`. A model that does not fit or that the
/// engine cannot run is never offered for inference.
fn offered_models(snapshot: &ModelAssessmentsSnapshot) -> BTreeMap<ModelAssessmentSubject, OfferedModel> {
    let entries = match &snapshot.models {
        ModelAssessmentDomainSnapshot::Available { entries, .. } => entries.as_slice(),
        ModelAssessmentDomainSnapshot::Pending { .. } => &[],
    };
    entries
        .iter()
        .filter_map(|entry| match &entry.state {
            ModelAssessmentEntryState::Assessed {
                capabilities,
                profiles,
                ..
            } => match profiles.first() {
                Some(ModelAssessment::Fits { served, .. }) => Some((
                    entry.subject.clone(),
                    OfferedModel {
                        capabilities: capabilities.clone(),
                        served: served.clone(),
                    },
                )),
                _ => None,
            },
            ModelAssessmentEntryState::Assessing | ModelAssessmentEntryState::Dropped => None,
        })
        .collect()
}

/// An offered model's OpenAI listing entry. A model that supports reasoning but has no default
/// effort is an incomplete assessment: it is left out of the listing rather than taking down every
/// other model's entry.
fn open_ai_model(
    id: String,
    owned_by: &'static str,
    name: String,
    description: String,
    context_length: u32,
    capabilities: perchcore_service_contracts::models::ModelCapabilities,
) -> Option<OpenAiModel> {
    let mut supported_parameters = vec!["max_tokens"];
    if capabilities.tools {
        supported_parameters.extend(["tools", "tool_choice"]);
    }
    if capabilities.structured_output {
        supported_parameters.extend(["structured_outputs", "response_format"]);
    }
    let reasoning = match (
        capabilities.reasoning.supported,
        capabilities.reasoning.default_effort,
    ) {
        (false, _) => None,
        (true, Some(default_effort)) => {
            supported_parameters.extend(["reasoning", "reasoning_effort"]);
            Some(OpenAiModelReasoning {
                default_enabled: default_effort != "none",
                mandatory: !capabilities
                    .reasoning
                    .efforts
                    .iter()
                    .any(|effort| effort == "none"),
                supported_efforts: capabilities.reasoning.efforts,
                default_effort,
            })
        }
        (true, None) => return None,
    };
    let mut input_modalities = vec!["text"];
    if capabilities.vision {
        input_modalities.push("image");
    }
    Some(OpenAiModel {
        id,
        object: "model",
        created: 0,
        owned_by,
        name,
        description,
        context_length,
        architecture: OpenAiModelArchitecture {
            input_modalities,
            output_modalities: vec!["text"],
        },
        supported_parameters,
        reasoning,
        top_provider: OpenAiTopProvider {
            context_length,
            max_completion_tokens: connector_max_output_tokens(context_length),
        },
    })
}

/// The service's OpenAPI document, in a module of its own for the lint
/// its derived frame needs.
mod document {
    #![allow(
        clippy::large_stack_frames,
        reason = "utoipa's derived `OpenApi::openapi` builds the whole document in one generated frame; it runs only as the document is built"
    )]

    use super::*;

    #[derive(OpenApi)]
    #[openapi(
        info(title = "PerchCore Inference Control Node", version = "0.1.0"),
        paths(
            health,
            hardware,
            get_hardware_devices,
            set_hardware_devices,
            get_hardware_memory_limits,
            set_hardware_memory_limits,
            get_model_store,
            set_model_store,
            get_model_idle_timeout,
            set_model_idle_timeout,
            get_explore,
            local_models_configuration,
            configure_local_models,
            local_models,
            refresh_local_models,
            remove_local_model_files,
            prune_local_drafters,
            inspect_model_candidate,
            stream_model_candidate_inspection,
            drafter_candidates,
            context_candidates,
            model_assessments,
            assess_model_candidate,
            model_downloads,
            start_model_download,
            cancel_model_download,
            pause_model_download,
            acknowledge_model_download_failure,
            standard_models,
            search_hugging_face_models,
            check_hugging_face_repository,
            resolve_hugging_face_repository,
            configure_hugging_face_credential,
            preview_model_load,
            ensure_model_instance,
            model_instances,
            model_instance,
            watch_inference_events,
            stop_model_instance,
            perchcore_serving::properties::props,
            perchcore_serving::chat::apply_template,
            perchcore_serving::chat::chat_completions,
            perchcore_serving::responses::responses,
            perchcore_serving::anthropic::anthropic_messages,
            perchcore_serving::anthropic::anthropic_count_tokens
        ),
        components(schemas(
            HealthResponse,
            HardwareSnapshot,
            ExploreResponse,
            LocalModelsConfiguration,
            LocalModelsResponse,
            LocalModelRemoval,
            DrafterPruning,
            CandidateInspectionRequest,
            CandidateInspection,
            DrafterCandidatesRequest,
            DrafterCandidatesResponse,
            ContextChoice,
            ContextAttachment,
            TightFitContext,
            ContextCandidatesRequest,
            ContextDrafterEffect,
            ContextRungPreview,
            ContextCandidatesResponse,
            DrafterWithheldReason,
            ModelCandidate,
            ModelAssessment,
            ModelDownloadsResponse,
            StartModelDownloadRequest,
            StartModelDownloadResponse,
            ModelDownload,
            ModelAssessmentsSnapshot,
            EnsureModelInstanceRequest,
            OpenAiModel,
            OpenAiModelArchitecture,
            OpenAiModelReasoning,
            OpenAiTopProvider,
            OpenAiModelsResponse,
            HuggingFaceModelSearchRequest,
            HuggingFaceModelSearchResults,
            HuggingFaceRepositoryCheckRequest,
            HuggingFaceRepositoryCheck,
            HuggingFaceRepositoryRequest,
            HuggingFaceRepositorySnapshot,
            HuggingFaceCredential,
            ModelLoadPlan,
            ModelInstancesSnapshot,
            ModelInstancesInvalidation,
            InferenceResourceInvalidation,
            PropsResponse,
            DefaultGenerationSettings,
            Modalities,
            TemplateCapabilitiesResponse,
            ApplyTemplateRequest,
            ApplyTemplateResponse,
            GrammarTriggerResponse,
            ChatCompletionRequest,
            ResponseCreateRequest,
            perchcore_serving::responses::ResponseObject,
            ChatMessageRequest,
            ChatContentRequest,
            ChatContentPartRequest,
            ChatReasoningRequest,
            ImageUrlRequest,
            ChatToolCallRequest,
            NamedFunctionCallRequest,
            ChatToolRequest,
            FunctionDefinitionRequest,
            FunctionType,
            ToolChoiceRequest,
            ToolChoiceModeRequest,
            FunctionToolChoiceRequest,
            FunctionNameRequest,
            AllowedToolsChoiceRequest,
            AllowedToolsType,
            AllowedToolsRequest,
            AllowedToolsModeRequest,
            AllowedToolRequest,
            ReasoningEffortRequest,
            ResponseFormatRequest,
            JsonSchemaRequest,
            StopRequest,
            StreamOptions,
            ChatCompletionChunk,
            ChatCompletionResponse,
            ChatCompletionChoice,
            ChatCompletionMessage,
            CompletionToolCall,
            CompletionFunctionCall,
            ChunkChoice,
            ChunkDelta,
            ChunkToolCall,
            ChunkFunctionDelta,
            Usage,
            Timings,
            ErrorResponse,
            ApiErrorBody,
            IcnBinaryIdentity,
            IcnStartupRecord,
            IcnStartupRecordType,
            IcnParentCommand,
            IcnParentCommandType,
            IcnInstallationDeclaration,
            ExecutionBackend,
            ModelLoadDevice,
            ModelMeshPlacement,
            HardwareInterconnect,
            DeviceSelectionMode,
            HardwareDeviceSelection,
            SetHardwareDevicesRequest,
            HardwareMemoryLimits,
            HardwareStoreMemoryLimit,
            ModelStoreLocation,
            SetModelStoreRequest,
            ModelIdleTimeout
        ))
    )]
    pub(super) struct IcnOpenApi;
}

use document::IcnOpenApi;

#[derive(Debug, Serialize)]
#[serde(rename_all = "kebab-case")]
#[allow(dead_code)]
enum StreamFraming {
    Sse,
    Ndjson,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "kebab-case")]
#[allow(dead_code)]
enum StreamTermination {
    Sentinel { value: &'static str },
    Eof,
    LongLived,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "kebab-case")]
#[allow(dead_code)]
enum StreamReconnect {
    None,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct StreamData {
    encoding: &'static str,
    schema: StreamSchemaRef,
}

#[derive(Debug, Serialize)]
struct StreamSchemaRef {
    #[serde(rename = "$ref")]
    reference: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct StreamMetadata {
    version: u8,
    response_status: u16,
    framing: StreamFraming,
    data: StreamData,
    termination: StreamTermination,
    reconnect: StreamReconnect,
}

trait StreamContract {
    type Event: ToSchema;
    const RESPONSE_STATUS: u16;
    fn metadata() -> StreamMetadata;
}

struct ChatCompletionStream;

impl StreamContract for ChatCompletionStream {
    type Event = ChatCompletionStreamEvent;
    const RESPONSE_STATUS: u16 = 200;
    fn metadata() -> StreamMetadata {
        StreamMetadata {
            version: 1,
            response_status: Self::RESPONSE_STATUS,
            framing: StreamFraming::Sse,
            data: StreamData {
                encoding: "json",
                schema: StreamSchemaRef {
                    reference: format!("#/components/schemas/{}", Self::Event::name()),
                },
            },
            termination: StreamTermination::Sentinel { value: "[DONE]" },
            reconnect: StreamReconnect::None,
        }
    }
}

struct ResponsesStream;

impl StreamContract for ResponsesStream {
    type Event = ResponseStreamEvent;
    const RESPONSE_STATUS: u16 = 200;

    fn metadata() -> StreamMetadata {
        StreamMetadata {
            version: 1,
            response_status: Self::RESPONSE_STATUS,
            framing: StreamFraming::Sse,
            data: StreamData {
                encoding: "json",
                schema: StreamSchemaRef {
                    reference: format!("#/components/schemas/{}", Self::Event::name()),
                },
            },
            termination: StreamTermination::Eof,
            reconnect: StreamReconnect::None,
        }
    }
}

struct CandidateInspectionStream;

impl StreamContract for CandidateInspectionStream {
    type Event = CandidateInspectionEvent;
    const RESPONSE_STATUS: u16 = 200;

    fn metadata() -> StreamMetadata {
        StreamMetadata {
            version: 1,
            response_status: Self::RESPONSE_STATUS,
            framing: StreamFraming::Sse,
            data: StreamData {
                encoding: "json",
                schema: StreamSchemaRef {
                    reference: format!("#/components/schemas/{}", Self::Event::name()),
                },
            },
            termination: StreamTermination::Eof,
            reconnect: StreamReconnect::None,
        }
    }
}

struct InferenceEventsStream;

impl StreamContract for InferenceEventsStream {
    type Event = InferenceResourceInvalidation;
    const RESPONSE_STATUS: u16 = 200;

    fn metadata() -> StreamMetadata {
        StreamMetadata {
            version: 1,
            response_status: Self::RESPONSE_STATUS,
            framing: StreamFraming::Sse,
            data: StreamData {
                encoding: "json",
                schema: StreamSchemaRef {
                    reference: format!("#/components/schemas/{}", Self::Event::name()),
                },
            },
            termination: StreamTermination::LongLived,
            reconnect: StreamReconnect::None,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum OpenApiExportError {
    #[error("OpenAPI operation {0} was not generated")]
    MissingOperation(&'static str),
    #[error("OpenAPI response {status} for {operation} was not generated")]
    MissingResponse {
        operation: &'static str,
        status: u16,
    },
    #[error("OpenAPI response {status} for {operation} does not declare {media_type}")]
    MissingMediaType {
        operation: &'static str,
        status: u16,
        media_type: &'static str,
    },
    #[error("failed to encode stream metadata: {0}")]
    Metadata(#[from] serde_json::Error),
}

pub fn openapi() -> Result<OpenApiDocument, OpenApiExportError> {
    static CACHED: OnceLock<OpenApiDocument> = OnceLock::new();
    if let Some(document) = CACHED.get() {
        return Ok(document.clone());
    }
    let document = build_openapi()?;
    Ok(CACHED.get_or_init(|| document).clone())
}

fn build_openapi() -> Result<OpenApiDocument, OpenApiExportError> {
    let mut document = IcnOpenApi::openapi();
    preserve_typed_request_client_contract(&mut document);
    attach_stream_contract::<ChatCompletionStream>(
        &mut document,
        "createChatCompletion",
        "text/event-stream",
    )?;
    attach_stream_contract::<ResponsesStream>(
        &mut document,
        "createResponse",
        "text/event-stream",
    )?;
    attach_stream_contract::<InferenceEventsStream>(
        &mut document,
        "watchInferenceEvents",
        "text/event-stream",
    )?;
    attach_stream_contract::<CandidateInspectionStream>(
        &mut document,
        "streamModelCandidateInspection",
        "text/event-stream",
    )?;
    Ok(document)
}

fn preserve_typed_request_client_contract(document: &mut OpenApiDocument) {
    const TYPED_REQUEST_SCHEMAS: [&str; 26] = [
        "AllowedToolRequest",
        "AllowedToolsChoiceRequest",
        "AllowedToolsRequest",
        "ChatCompletionRequest",
        "ChatReasoningRequest",
        "ChatToolCallRequest",
        "ChatToolRequest",
        "CountTokensRequest",
        "CustomTool",
        "FunctionDefinitionRequest",
        "FunctionNameRequest",
        "FunctionToolChoiceRequest",
        "ImageUrlRequest",
        "JsonSchemaRequest",
        "Message",
        "MessagesRequest",
        "NamedFunctionCallRequest",
        "ResponseCreateRequest",
        "ResponseFunctionCall",
        "ResponseFunctionCallOutput",
        "ResponseFunctionTool",
        "ResponseInputMessage",
        "ResponseReasoning",
        "ResponseReasoningInput",
        "ResponseText",
        "StreamOptions",
    ];
    let Some(components) = document.components.as_mut() else {
        return;
    };
    for name in TYPED_REQUEST_SCHEMAS {
        if let Some(RefOr::T(Schema::Object(schema))) = components.schemas.get_mut(name) {
            schema.additional_properties = Some(Box::new(AdditionalProperties::FreeForm(false)));
        }
    }
}

fn attach_stream_contract<C: StreamContract>(
    document: &mut OpenApiDocument,
    operation_id: &'static str,
    media_type: &'static str,
) -> Result<(), OpenApiExportError> {
    let mut schemas = vec![(C::Event::name().into_owned(), C::Event::schema())];
    C::Event::schemas(&mut schemas);
    document
        .components
        .get_or_insert_with(Components::new)
        .schemas
        .extend(schemas);
    let operation = find_operation(document, operation_id)
        .ok_or(OpenApiExportError::MissingOperation(operation_id))?;
    let status = C::RESPONSE_STATUS.to_string();
    let response =
        operation
            .responses
            .responses
            .get(&status)
            .ok_or(OpenApiExportError::MissingResponse {
                operation: operation_id,
                status: C::RESPONSE_STATUS,
            })?;
    let RefOr::T(response) = response else {
        return Err(OpenApiExportError::MissingResponse {
            operation: operation_id,
            status: C::RESPONSE_STATUS,
        });
    };
    if !response.content.contains_key(media_type) {
        return Err(OpenApiExportError::MissingMediaType {
            operation: operation_id,
            status: C::RESPONSE_STATUS,
            media_type,
        });
    }
    let metadata = serde_json::to_value(C::metadata())?;
    operation
        .extensions
        .get_or_insert_with(Extensions::default)
        .insert(STREAM_EXTENSION.into(), metadata);
    Ok(())
}

fn find_operation<'a>(
    document: &'a mut OpenApiDocument,
    operation_id: &str,
) -> Option<&'a mut Operation> {
    for item in document.paths.paths.values_mut() {
        for operation in [
            &mut item.get,
            &mut item.put,
            &mut item.post,
            &mut item.delete,
            &mut item.options,
            &mut item.head,
            &mut item.patch,
            &mut item.trace,
        ] {
            if operation
                .as_ref()
                .and_then(|operation| operation.operation_id.as_deref())
                == Some(operation_id)
            {
                return operation.as_mut();
            }
        }
    }
    None
}
