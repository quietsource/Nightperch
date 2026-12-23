//! Device selection over the Seismic topology (integration spec §5.5).
//!
//! A host either names the device (a backend or an exact selector) or asks
//! for automatic selection. Automatic selection takes backends in the fixed
//! order Metal > CUDA > Vulkan > CPU and uses the first backend that has a
//! usable device. Within a backend, whether automatic or requested by name,
//! a usable discrete GPU comes before every other usable device (an
//! integrated GPU sharing host memory), then Seismic's enumeration order
//! decides. A device is usable when Seismic reports it available (its
//! driver or loader is present and it meets its backend's floor; Seismic
//! discovery is the authority) and its memory backing is established.
//! Automatic Vulkan candidates are GPUs: a software Vulkan device (lavapipe)
//! is never an accelerator, so the native CPU backend is automatic when no
//! accelerator is usable. Selection orders devices by kind only, never by
//! fit or speed. An exact selector resolves exactly that device or fails.

use crate::ExecutionPath;
use seismic::{
    Availability, BackendName, DeviceTopology, DiagnosticSource, Executor, ExecutorKind,
    ExecutorSelector,
};
use std::{fmt, str::FromStr};

/// Which device the host asks the engine to execute on. Its text form is
/// its stable, cross-process encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeviceRequest {
    /// The automatic rule: first usable device of the first usable backend.
    Automatic,
    /// The first usable device of this backend.
    Backend(BackendName),
    /// Exactly this device.
    Selector(ExecutorSelector),
}

/// The automatic backend order.
pub const AUTOMATIC_BACKEND_ORDER: [BackendName; 4] = [
    BackendName::Metal,
    BackendName::Cuda,
    BackendName::Vulkan,
    BackendName::Cpu,
];

impl fmt::Display for DeviceRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Automatic => formatter.write_str("auto"),
            Self::Backend(backend) => formatter.write_str(backend.as_str()),
            Self::Selector(selector) => write!(formatter, "{selector}"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceRequestParseError(String);

impl fmt::Display for DeviceRequestParseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "invalid device `{}`: expected auto, metal, cuda, vulkan, cpu, or an exact selector (host-cpu, metal:<id>, cuda:<uuid>, vulkan:<uuid>)",
            self.0
        )
    }
}

impl std::error::Error for DeviceRequestParseError {}

impl FromStr for DeviceRequest {
    type Err = DeviceRequestParseError;

    /// Parses exactly the [`fmt::Display`] form.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        if text == "auto" {
            return Ok(Self::Automatic);
        }
        if let Some(backend) = BackendName::parse(text) {
            return Ok(Self::Backend(backend));
        }
        text.parse::<ExecutorSelector>()
            .map(Self::Selector)
            .map_err(|_| DeviceRequestParseError(text.to_owned()))
    }
}

impl serde::Serialize for DeviceRequest {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> serde::Deserialize<'de> for DeviceRequest {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = <String as serde::Deserialize>::deserialize(deserializer)?;
        text.parse().map_err(serde::de::Error::custom)
    }
}

/// Why a discovered device cannot be selected, when it cannot. `None` means
/// the device is usable. This is Seismic's own reason (for example a driver
/// below the backend floor), surfaced unchanged.
pub fn unusable_reason(device: &Executor) -> Option<&str> {
    match device.availability() {
        Availability::Unavailable { reason } => Some(reason),
        Availability::Available => None,
    }
}

fn automatic_candidate(device: &Executor) -> bool {
    device.backend() != BackendName::Vulkan || is_gpu(device.kind())
}

fn is_gpu(kind: ExecutorKind) -> bool {
    matches!(
        kind,
        ExecutorKind::IntegratedGpu | ExecutorKind::DiscreteGpu
    )
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SelectionError {
    /// No usable device matches the request. `evidence` names each matching
    /// device's unusable reason and each relevant backend's discovery
    /// diagnostic.
    NoCandidate {
        path: ExecutionPath,
        request: DeviceRequest,
        evidence: Vec<String>,
    },
}

impl fmt::Display for SelectionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoCandidate {
                path,
                request,
                evidence,
            } => write!(
                formatter,
                "no device matching `{request}` can execute {path}: {}",
                evidence.join("; ")
            ),
        }
    }
}

impl std::error::Error for SelectionError {}

pub fn select(
    topology: &DeviceTopology,
    path: ExecutionPath,
    request: DeviceRequest,
) -> Result<Executor, SelectionError> {
    let backends: &[BackendName] = match request {
        DeviceRequest::Automatic => &AUTOMATIC_BACKEND_ORDER,
        DeviceRequest::Backend(backend) => &[backend],
        DeviceRequest::Selector(selector) => {
            return match topology.resolve(selector) {
                Some(device) => match unusable_reason(device) {
                    None => Ok(device.clone()),
                    Some(reason) => Err(SelectionError::NoCandidate {
                        path,
                        request,
                        evidence: vec![format!(
                            "{} ({}): {reason}",
                            device.selector(),
                            device.name()
                        )],
                    }),
                },
                None => Err(SelectionError::NoCandidate {
                    path,
                    request,
                    evidence: vec![format!("device {selector} was not discovered")],
                }),
            };
        }
    };
    let mut evidence = Vec::new();
    for &backend in backends {
        let candidates = || {
            topology.executors().iter().filter(move |device| {
                device.backend() == backend
                    && (request != DeviceRequest::Automatic || automatic_candidate(device))
            })
        };
        // `min_by_key` keeps the first of equal keys: enumeration order
        // within each kind.
        if let Some(device) = candidates()
            .filter(|device| unusable_reason(device).is_none())
            .min_by_key(|device| device.kind() != ExecutorKind::DiscreteGpu)
        {
            return Ok(device.clone());
        }
        evidence.extend(candidates().filter_map(|device| {
            unusable_reason(device)
                .map(|reason| format!("{} ({}): {reason}", device.selector(), device.name()))
        }));
        evidence.extend(
            topology
                .diagnostics()
                .iter()
                .filter(|diagnostic| diagnostic.source == DiagnosticSource::Backend(backend))
                .map(|diagnostic| format!("{}: {}", backend.as_str(), diagnostic.message)),
        );
    }
    if evidence.is_empty() {
        evidence.push("no matching device was discovered".into());
    }
    Err(SelectionError::NoCandidate {
        path,
        request,
        evidence,
    })
}
