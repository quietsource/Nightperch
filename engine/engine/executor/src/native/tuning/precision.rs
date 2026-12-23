//! The caller's numerical requirement for a load: `margin_bits`, the
//! minimum fidelity margin (in bits) relative to half the model's
//! storage-resolution fidelity (`0.5 * N(b_model)`), and whether a streamed
//! load's misses may be computed on the CPU in its own arithmetic. There are
//! no per-operation tolerances and no precision declarations.
use seismic::{BoundEntry, Entry, Finite, NumericalRequirement};

/// A load's profile. It crosses the worker wire in the load's manifest, so
/// it serializes every field; a profile file states only what differs from
/// the standard ([`Self::read`]).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NumericalProfile {
    pub margin_bits: Finite,
    /// Whether a streamed layer's CPU site may compute its misses: its
    /// arithmetic is admitted against `margin_bits` by its own qualification.
    /// Without, no site verdict is requested or used and every miss is the
    /// device's.
    pub cpu_sites: bool,
}

/// A checked profile.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedNumericalProfile {
    margin_bits: f64,
    cpu_sites: bool,
}

/// The standard fidelity margin in bits: `1.85` bits above half the model's
/// storage-resolution fidelity (`ε <= 2^(-1.85) * sqrt(max(b_sto, 1.660e-3))`).
const STANDARD_MARGIN_BITS: Finite = Finite::from_finite(seismic::MARGIN_BITS);

/// The element parameter a kernel's activations are stored as, where the
/// kernel has one.
const ACTIVATION_ELEMENT: &str = "A";

/// The finest (minimum) relative rounding noise among `weights`, or `None`
/// when no weight carries floating/quantized rounding noise.
fn min_weight_noise(weights: impl IntoIterator<Item = seismic::Element>) -> Option<f64> {
    weights
        .into_iter()
        .filter_map(|element| element.relative_rounding_noise())
        .reduce(f64::min)
}

impl ResolvedNumericalProfile {
    /// Fidelity margin in bits: `N(ε) >= 0.5 * N(b_model) + margin_bits`.
    pub fn margin_bits(&self) -> f64 {
        self.margin_bits
    }

    /// The engine's standard profile, resolved.
    pub fn standard() -> &'static Self {
        static STANDARD: std::sync::OnceLock<ResolvedNumericalProfile> =
            std::sync::OnceLock::new();
        STANDARD.get_or_init(|| {
            NumericalProfile::standard()
                .resolve()
                .expect("the standard profile resolves")
        })
    }

    /// What the candidates of the unit of `entry` are held to under this
    /// profile: fidelity margin against the unit's storage resolution (sharpest
    /// bound matrix weight noise combined in quadrature with activation rounding
    /// noise).
    pub(super) fn requirement<E: Entry>(&self, entry: &BoundEntry<E>) -> NumericalRequirement {
        let activation = entry
            .element(ACTIVATION_ELEMENT)
            .and_then(|element| element.dtype());
        self.requirement_with_weights(activation, entry.matrix_weights())
    }

    /// What a unit whose activations are stored as `activation` (with no bound
    /// weights) is held to under this profile.
    pub(crate) fn requirement_of(&self, activation: Option<seismic::DType>) -> NumericalRequirement {
        self.requirement_with_weights(activation, std::iter::empty())
    }

    /// What a unit with activations `activation` and bound weights `weights`
    /// is held to under this profile.
    pub(crate) fn requirement_with_weights(
        &self,
        activation: Option<seismic::DType>,
        weights: impl IntoIterator<Item = seismic::Element>,
    ) -> NumericalRequirement {
        NumericalRequirement::FidelityMargin {
            margin_bits: self.margin_bits,
            activation: activation.filter(|dtype| dtype.is_float()),
            weight_noise: min_weight_noise(weights),
        }
    }

    /// What a streamed layer's CPU site, whose pool computes in `activation`
    /// over `weights`, is held to under this profile
    /// ([`Self::requirement_with_weights`]); none where the profile approves no
    /// CPU site ([`NumericalProfile::cpu_sites`]), so no verdict is requested or
    /// read and every miss is the device's.
    pub(crate) fn site_requirement(
        &self,
        activation: Option<seismic::DType>,
        weights: impl IntoIterator<Item = seismic::Element>,
    ) -> Option<NumericalRequirement> {
        self.cpu_sites
            .then(|| self.requirement_with_weights(activation, weights))
    }
}

impl NumericalProfile {
    /// The engine's standard profile.
    pub fn standard() -> Self {
        Self {
            margin_bits: STANDARD_MARGIN_BITS,
            cpu_sites: true,
        }
    }

    /// The profile file at `path` (`--numerical-profile`).
    pub fn read(path: &std::path::Path) -> Result<Self, String> {
        std::fs::read(path)
            .map_err(|error| error.to_string())
            .and_then(|bytes| Self::from_json(&bytes))
            .map_err(|error| format!("numerical profile {}: {error}", path.display()))
    }

    /// A profile file's: the standard profile with the fields the file's
    /// object states in place of its own, so `{"cpu_sites": false}` is the
    /// standard margin with no CPU sites. A field the profile does not have is
    /// refused.
    fn from_json(bytes: &[u8]) -> Result<Self, String> {
        let serde_json::Value::Object(stated) = serde_json::from_slice(bytes).map_err(|error| error.to_string())? else {
            return Err("a numerical profile is a JSON object".into());
        };
        let serde_json::Value::Object(mut profile) =
            serde_json::to_value(Self::standard()).expect("a profile serializes")
        else {
            unreachable!("a profile serializes as an object")
        };
        profile.extend(stated);
        serde_json::from_value(serde_json::Value::Object(profile)).map_err(|error| error.to_string())
    }

    pub fn resolve(&self) -> Result<ResolvedNumericalProfile, String> {
        Ok(ResolvedNumericalProfile {
            margin_bits: self.margin_bits.get(),
            cpu_sites: self.cpu_sites,
        })
    }
}
