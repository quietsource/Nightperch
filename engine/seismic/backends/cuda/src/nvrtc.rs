//! NVRTC: the bundled runtime compiler that forms authored CUDA C++ native
//! kernels for the opened device's exact architecture.
//!
//! NVRTC is an owned native dependency of the CUDA backend. It is loaded from
//! exactly one directory:
//!
//! - the installation's runtime directory, `runtime/` beside the executable's
//!   `bin/` directory (`<executable>/../runtime/`), where the release, the local
//!   development installation and every test layout place it; or
//! - the directory named by [`DIRECTORY_SETTING`], an explicit engine
//!   development setting for running outside an installation layout (for
//!   example a CUDA toolkit's library directory) that replaces the
//!   installation's runtime directory.
//!
//! There is no search-path fallback.
//!
//! The directory holds the NVRTC shared library (`libnvrtc.so.<major>` on
//! Linux, `nvrtc64_<major>0_0.dll` on Windows) and the builtins library of the
//! same release (`libnvrtc-builtins.so.<major>.<minor>` /
//! `nvrtc-builtins64_<major><minor>.dll`). NVRTC opens its builtins by file
//! name when it compiles; the loader binds the builtins from the same
//! directory first, so NVRTC never resolves them through the dynamic loader's
//! ambient search.

use libloading::Library;
use seismic_native_target::ToolchainUnavailable;
use std::ffi::{c_char, c_int, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

type NvrtcResult = c_int;
type Program = *mut std::ffi::c_void;

/// The NVRTC major version the backend bundles (release 13.5 on Windows ARM64,
/// where NVIDIA first shipped CUDA in the 13.x series; release 12.9 on all
/// other targets). It sets the driver floor: CUDA minor-version compatibility
/// guarantees its CUBIN on every driver of the same major
/// (`DriverApiVersion::MINIMUM`).
#[cfg(all(target_os = "windows", target_arch = "aarch64"))]
pub const BUNDLED_MAJOR: u32 = 13;

/// The NVRTC major version the backend bundles (release 12.9 on Linux and
/// Windows x64; release 13.5 on Windows ARM64). It sets the driver floor: CUDA
/// minor-version compatibility guarantees its CUBIN on every driver of the
/// same major (`DriverApiVersion::MINIMUM`).
#[cfg(not(all(target_os = "windows", target_arch = "aarch64")))]
pub const BUNDLED_MAJOR: u32 = 12;

/// Environment setting naming the directory that holds NVRTC and its
/// builtins, in place of the installation's runtime directory. It is an
/// engine development setting, not part of the installed runtime contract.
pub const DIRECTORY_SETTING: &str = "SEISMIC_NVRTC_DIRECTORY";

/// The NVRTC major versions accepted when [`DIRECTORY_SETTING`] overrides the
/// installation's runtime directory. [`BUNDLED_MAJOR`] is tried first so a
/// directory carrying both majors keeps the bundled ABI.
const OVERRIDE_MAJORS: &[u32] = match BUNDLED_MAJOR {
    12 => &[12, 13],
    13 => &[13],
    _ => unreachable!(),
};

/// The NVRTC shared library file name for CUDA `major`.
fn library_name(major: u32) -> String {
    if cfg!(target_os = "windows") {
        format!("nvrtc64_{major}0_0.dll")
    } else {
        format!("libnvrtc.so.{major}")
    }
}

/// The builtins library NVRTC `major.minor` opens by name.
fn builtins_library(major: u32, minor: u32) -> String {
    if cfg!(target_os = "windows") {
        format!("nvrtc-builtins64_{major}{minor}.dll")
    } else {
        format!("libnvrtc-builtins.so.{major}.{minor}")
    }
}

struct Nvrtc {
    error_string: unsafe extern "C" fn(NvrtcResult) -> *const c_char,
    create: unsafe extern "C" fn(
        *mut Program,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> NvrtcResult,
    destroy: unsafe extern "C" fn(*mut Program) -> NvrtcResult,
    compile: unsafe extern "C" fn(Program, c_int, *const *const c_char) -> NvrtcResult,
    log_size: unsafe extern "C" fn(Program, *mut usize) -> NvrtcResult,
    log: unsafe extern "C" fn(Program, *mut c_char) -> NvrtcResult,
    cubin_size: unsafe extern "C" fn(Program, *mut usize) -> NvrtcResult,
    cubin: unsafe extern "C" fn(Program, *mut c_char) -> NvrtcResult,
    ptx_size: unsafe extern "C" fn(Program, *mut usize) -> NvrtcResult,
    ptx: unsafe extern "C" fn(Program, *mut c_char) -> NvrtcResult,
    add_name_expression: unsafe extern "C" fn(Program, *const c_char) -> NvrtcResult,
    get_lowered_name:
        unsafe extern "C" fn(Program, *const c_char, *mut *const c_char) -> NvrtcResult,
    arch_count: unsafe extern "C" fn(*mut c_int) -> NvrtcResult,
    archs: unsafe extern "C" fn(*mut c_int) -> NvrtcResult,
    /// `(major, minor)` as reported by the loaded library.
    release: (u32, u32),
    /// Keeps the builtins bound for NVRTC's by-name open.
    _builtins: Library,
    _library: Library,
}

// Function pointers into libraries kept alive by the same value. NVRTC
// programs are created and destroyed per compilation; the API is thread-safe
// for distinct programs.
unsafe impl Send for Nvrtc {}
unsafe impl Sync for Nvrtc {}

static NVRTC: OnceLock<Result<Arc<Nvrtc>, ToolchainUnavailable>> = OnceLock::new();

/// The installation directory, beside `bin/`, that holds NVRTC.
const RUNTIME_DIRECTORY: &str = "runtime";

/// Where NVRTC is loaded from and which CUDA major versions that source
/// permits.
#[derive(Clone, Debug, PartialEq, Eq)]
struct NvrtcSource {
    directory: PathBuf,
    allowed_majors: &'static [u32],
}

/// The one directory and major-version policy NVRTC is loaded from.
fn source() -> Result<NvrtcSource, ToolchainUnavailable> {
    resolve_source(std::env::var_os(DIRECTORY_SETTING), std::env::current_exe)
}

/// The development setting when present (accepting [`OVERRIDE_MAJORS`]),
/// otherwise the runtime directory of the installation whose `bin/` holds
/// `executable` (strictly requiring [`BUNDLED_MAJOR`]).
fn resolve_source(
    setting: Option<std::ffi::OsString>,
    executable: impl FnOnce() -> std::io::Result<PathBuf>,
) -> Result<NvrtcSource, ToolchainUnavailable> {
    if let Some(directory) = setting {
        return Ok(NvrtcSource {
            directory: PathBuf::from(directory),
            allowed_majors: OVERRIDE_MAJORS,
        });
    }
    let executable = executable().map_err(|error| ToolchainUnavailable::Unlocated {
        reason: format!("the executable path is unavailable: {error}"),
    })?;
    let root = executable
        .parent()
        .and_then(Path::parent)
        .ok_or_else(|| ToolchainUnavailable::Unlocated {
            reason: format!(
                "{} is not inside an installation's bin directory",
                executable.display()
            ),
        })?;
    Ok(NvrtcSource {
        directory: root.join(RUNTIME_DIRECTORY),
        allowed_majors: &[BUNDLED_MAJOR],
    })
}

/// Find the first NVRTC shared library present in `directory` among
/// `allowed_majors`, returning `(major, library_file_name)`.
fn select_library(
    directory: &Path,
    allowed_majors: &[u32],
) -> Result<(u32, String), ToolchainUnavailable> {
    for &major in allowed_majors {
        let name = library_name(major);
        if directory.join(&name).is_file() {
            return Ok((major, name));
        }
    }
    let expected = allowed_majors
        .iter()
        .map(|&major| library_name(major))
        .collect::<Vec<_>>()
        .join(" or ");
    Err(ToolchainUnavailable::Missing {
        library: expected,
        directory: directory.to_path_buf(),
    })
}

fn validate_release(
    expected_major: u32,
    library: &str,
    path: &Path,
    major: c_int,
    minor: c_int,
) -> Result<(u32, u32), ToolchainUnavailable> {
    let (Ok(major), Ok(minor)) = (u32::try_from(major), u32::try_from(minor)) else {
        return Err(ToolchainUnavailable::Unusable {
            library: library.to_owned(),
            path: path.to_path_buf(),
            reason: format!("nvrtcVersion returned negative release {major}.{minor}"),
        });
    };
    if major != expected_major {
        return Err(ToolchainUnavailable::IncompatibleVersion {
            library: library.to_owned(),
            path: path.to_path_buf(),
            found: format!("{major}.{minor}"),
            required: format!("{expected_major}.x"),
        });
    }
    Ok((major, minor))
}

fn open(directory: &Path, library: &str) -> Result<(PathBuf, Library), ToolchainUnavailable> {
    let path = directory.join(library);
    if !path.is_file() {
        return Err(ToolchainUnavailable::Missing {
            library: library.to_owned(),
            directory: directory.to_path_buf(),
        });
    }
    // Both libraries are NVIDIA's documented redistributable C ABI.
    let loaded =
        unsafe { Library::new(&path) }.map_err(|error| ToolchainUnavailable::Unusable {
            library: library.to_owned(),
            path: path.clone(),
            reason: error.to_string(),
        })?;
    Ok((path, loaded))
}

fn load_from(source: &NvrtcSource) -> Result<Nvrtc, ToolchainUnavailable> {
    let (expected_major, library_file) =
        select_library(&source.directory, source.allowed_majors)?;
    let (path, library) = open(&source.directory, &library_file)?;
    macro_rules! symbol {
        ($name:literal) => {
            *unsafe { library.get(concat!($name, "\0").as_bytes()) }.map_err(|error| {
                ToolchainUnavailable::Unusable {
                    library: library_file.clone(),
                    path: path.clone(),
                    reason: format!("{}: {error}", $name),
                }
            })?
        };
    }
    let version: unsafe extern "C" fn(*mut c_int, *mut c_int) -> NvrtcResult =
        symbol!("nvrtcVersion");
    let (mut major, mut minor) = (0, 0);
    if unsafe { version(&mut major, &mut minor) } != 0 {
        return Err(ToolchainUnavailable::Unusable {
            library: library_file,
            path,
            reason: "nvrtcVersion failed".into(),
        });
    }
    let release = validate_release(expected_major, &library_file, &path, major, minor)?;
    let (_, builtins) = open(&source.directory, &builtins_library(release.0, release.1))?;
    Ok(Nvrtc {
        error_string: symbol!("nvrtcGetErrorString"),
        create: symbol!("nvrtcCreateProgram"),
        destroy: symbol!("nvrtcDestroyProgram"),
        compile: symbol!("nvrtcCompileProgram"),
        log_size: symbol!("nvrtcGetProgramLogSize"),
        log: symbol!("nvrtcGetProgramLog"),
        cubin_size: symbol!("nvrtcGetCUBINSize"),
        cubin: symbol!("nvrtcGetCUBIN"),
        ptx_size: symbol!("nvrtcGetPTXSize"),
        ptx: symbol!("nvrtcGetPTX"),
        add_name_expression: symbol!("nvrtcAddNameExpression"),
        get_lowered_name: symbol!("nvrtcGetLoweredName"),
        arch_count: symbol!("nvrtcGetNumSupportedArchs"),
        archs: symbol!("nvrtcGetSupportedArchs"),
        release,
        _builtins: builtins,
        _library: library,
    })
}

impl Nvrtc {
    fn get() -> Result<Arc<Self>, ToolchainUnavailable> {
        NVRTC
            .get_or_init(|| load_from(&source()?).map(Arc::new))
            .clone()
    }

    fn describe(&self, result: NvrtcResult) -> String {
        let text = unsafe { (self.error_string)(result) };
        if text.is_null() {
            format!("NVRTC error {result}")
        } else {
            unsafe { CStr::from_ptr(text) }
                .to_string_lossy()
                .into_owned()
        }
    }

    fn check(&self, result: NvrtcResult, operation: &'static str) -> Result<(), NvrtcError> {
        if result == 0 {
            Ok(())
        } else {
            Err(NvrtcError::Call {
                operation,
                message: self.describe(result),
            })
        }
    }

    fn supported_architectures(&self) -> Result<Vec<u32>, NvrtcError> {
        let mut count = 0;
        self.check(
            unsafe { (self.arch_count)(&mut count) },
            "architecture count",
        )?;
        let mut archs = vec![0 as c_int; usize::try_from(count).unwrap_or(0)];
        self.check(unsafe { (self.archs)(archs.as_mut_ptr()) }, "architectures")?;
        Ok(archs.into_iter().map(|arch| arch as u32).collect())
    }
}

/// A failed native CUDA formation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NvrtcError {
    Unavailable(ToolchainUnavailable),
    /// The device's architecture is outside the loaded NVRTC's target set.
    UnsupportedArchitecture {
        architecture: u32,
        supported: Vec<u32>,
    },
    /// NVRTC rejected the source; `log` is its program log.
    Compilation {
        log: String,
    },
    /// An NVRTC API call other than compilation failed.
    Call {
        operation: &'static str,
        message: String,
    },
}

impl std::fmt::Display for NvrtcError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unavailable(error) => write!(f, "NVRTC is unavailable: {error}"),
            Self::UnsupportedArchitecture {
                architecture,
                supported,
            } => write!(
                f,
                "architecture sm_{architecture} is not supported by the loaded NVRTC ({supported:?})"
            ),
            Self::Compilation { log } => write!(f, "NVRTC compilation failed:\n{log}"),
            Self::Call { operation, message } => write!(f, "NVRTC {operation}: {message}"),
        }
    }
}

/// Options fixed for every native formation. Numerics-changing defaults are
/// pinned to IEEE-preserving values; kernels contract explicitly with
/// `seismic_fma_rn` (or use the explicit approximate helpers) where their
/// numerical contract allows. These options are part of every CUDA native
/// artifact identity.
pub const COMPILE_OPTIONS: &[&str] = &[
    "--std=c++17",
    "--fmad=false",
    "--ftz=false",
    "--prec-div=true",
    "--prec-sqrt=true",
];

/// How NVRTC targets a device architecture: directly to a native CUBIN when
/// NVRTC supports `sm_<architecture>`, or to forward-compatible baseline PTX
/// (`compute_<virtual_architecture>`) linked by the CUDA driver's JIT when the
/// device's architecture is newer than NVRTC's native target set (for example
/// Jetson AGX Thor `sm_110` or future architectures on bundled NVRTC 12.9).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormationTarget {
    /// Direct CUBIN for `sm_<architecture>` (or `sm_<architecture>a` from 90 up).
    Cubin { architecture: u32 },
    /// Forward-compatible baseline PTX for `compute_<virtual_architecture>`,
    /// linked to a native CUBIN for `sm_<device_architecture>` by the driver JIT.
    Ptx {
        device_architecture: u32,
        virtual_architecture: u32,
    },
}

impl FormationTarget {
    /// The target device's numeric compute capability (`major * 10 + minor`).
    pub const fn device_architecture(self) -> u32 {
        match self {
            Self::Cubin { architecture } => architecture,
            Self::Ptx {
                device_architecture,
                ..
            } => device_architecture,
        }
    }

    /// The `-arch=...` value passed to NVRTC.
    pub fn nvrtc_arch_flag(self) -> String {
        match self {
            Self::Cubin { architecture } => target(architecture),
            Self::Ptx {
                virtual_architecture,
                ..
            } => format!("compute_{virtual_architecture}"),
        }
    }

    /// Whether this formation compiles natively for the `sm_12x` architecture-
    /// specific feature set (`sm_120a`/`sm_121a`), which enables `PROJECTION_FP4_MMA`.
    pub const fn supports_fp4_mma(self) -> bool {
        matches!(self, Self::Cubin { architecture } if architecture / 10 == 12)
    }

    /// Whether NVRTC emits forward-compatible PTX for the driver JIT rather
    /// than a native CUBIN directly.
    pub const fn is_ptx(self) -> bool {
        matches!(self, Self::Ptx { .. })
    }
}

/// Everything about one NVRTC formation that determines its output besides
/// the source: the compiler release, the target and the options.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Formation {
    pub release: (u32, u32),
    pub target: FormationTarget,
    pub options: &'static [&'static str],
}

impl Formation {
    /// A direct-CUBIN formation for `architecture` under `release` and
    /// [`COMPILE_OPTIONS`].
    pub const fn cubin(release: (u32, u32), architecture: u32) -> Self {
        Self {
            release,
            target: FormationTarget::Cubin { architecture },
            options: COMPILE_OPTIONS,
        }
    }

    /// The oldest CUDA driver API guaranteed to accept this formation's output:
    /// - direct CUBINs follow CUDA minor-version compatibility
    ///   ([`crate::DriverApiVersion::MINIMUM`], e.g. CUDA 12.0 / R525);
    /// - forward-compatible PTX carries NVRTC's own PTX ISA revision, which
    ///   requires a driver at least as new as NVRTC's `(major, minor)` release.
    pub const fn minimum_driver_api(&self) -> crate::DriverApiVersion {
        match self.target {
            FormationTarget::Cubin { .. } => crate::DriverApiVersion(self.release.0 * 1000),
            FormationTarget::Ptx { .. } => {
                crate::DriverApiVersion(self.release.0 * 1000 + self.release.1 * 10)
            }
        }
    }

    /// Check that `driver_api` meets [`Self::minimum_driver_api`], returning a
    /// human-readable explanation if the driver is too old for this formation.
    pub fn check_driver_api(&self, driver_api: crate::DriverApiVersion) -> Result<(), String> {
        let required = self.minimum_driver_api();
        if driver_api >= required {
            return Ok(());
        }
        let output = match self.target {
            FormationTarget::Cubin { .. } => "CUBIN",
            FormationTarget::Ptx { .. } => "forward-compatible PTX",
        };
        Err(format!(
            "driver API {driver_api} is below {required}: \
             {output} from NVRTC {}.{} for sm_{} requires a CUDA {required} driver",
            self.release.0,
            self.release.1,
            self.target.device_architecture(),
        ))
    }

    /// Whether this formation enables `sm_12xa` FP4 MMA instructions.
    pub const fn supports_fp4_mma(&self) -> bool {
        self.target.supports_fp4_mma()
    }
}

impl std::fmt::Display for Formation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.target {
            FormationTarget::Cubin { architecture } => write!(
                f,
                "nvrtc {}.{};{};{}",
                self.release.0,
                self.release.1,
                target(architecture),
                self.options.join(" ")
            ),
            FormationTarget::Ptx {
                device_architecture,
                virtual_architecture,
            } => write!(
                f,
                "nvrtc {}.{};compute_{virtual_architecture}->sm_{device_architecture};{}",
                self.release.0,
                self.release.1,
                self.options.join(" ")
            ),
        }
    }
}

/// Minimum compute capability of the CUDA backend's baseline kernels (`sm_80`).
const BASELINE_FLOOR: u32 = 80;

/// Whether `architecture` is a stable, forward-compatible baseline virtual
/// architecture for PTX emission (`compute_<architecture>` without `a`/`f`):
///
/// - At or above the `sm_80` kernel floor (`cp.async`, `mma.sync` bf16/f16/s8).
/// - A `.0` major baseline (`compute_80`, `compute_90`, `compute_100`, ...)
///   or `compute_89` (Ada baseline adding FP8 E4M3 conversions). Excludes
///   minor-specific or renamed targets such as `101` (which CUDA 13 replaced
///   with `110`) and `103`.
/// - Excludes the `12x` family (`120`/`121`), because CUDA kernel sources gate
///   `sm_120a`/`sm_121a` architecture-specific FP4 MMA instructions on
///   `__CUDA_ARCH__ / 100 == 12`, which are illegal in baseline PTX and not
///   forward-compatible beyond `12x`.
const fn is_forward_compatible_ptx_baseline(architecture: u32) -> bool {
    architecture >= BASELINE_FLOOR
        && architecture / 10 != 12
        && (architecture.is_multiple_of(10) || architecture == 89)
}

/// Resolve the NVRTC target for `device_architecture` against NVRTC's
/// `supported` architecture list.
///
/// Prefers a direct CUBIN when `supported` contains `device_architecture`;
/// otherwise selects the highest forward-compatible baseline virtual
/// architecture strictly below `device_architecture` in `supported`.
pub(crate) fn select_target(device_architecture: u32, supported: &[u32]) -> Option<FormationTarget> {
    if supported.contains(&device_architecture) {
        return Some(FormationTarget::Cubin {
            architecture: device_architecture,
        });
    }
    let virtual_architecture = supported
        .iter()
        .copied()
        .filter(|&arch| arch < device_architecture && is_forward_compatible_ptx_baseline(arch))
        .max()?;
    Some(FormationTarget::Ptx {
        device_architecture,
        virtual_architecture,
    })
}

/// The NVRTC target of `sm_<architecture>`: from compute capability 9.0 its
/// architecture-specific feature set (`sm_<architecture>a`), so a kernel may
/// use every instruction of the device it is compiled for (FP4 block-scaled
/// MMA on sm_120 and sm_121). The CUBIN runs on that architecture alone, as
/// every formation's does.
fn target(architecture: u32) -> String {
    if architecture_specific(architecture) {
        format!("sm_{architecture}a")
    } else {
        format!("sm_{architecture}")
    }
}

/// Whether the target of `sm_<architecture>` is its architecture-specific
/// feature set ([`target`]).
fn architecture_specific(architecture: u32) -> bool {
    architecture >= 90
}

/// The macros device compilation guarantees across supported CUDA toolkits
/// (including CUDA 12.8, which does not predefine CUDA 12.9's
/// `__CUDA_ARCH_SPECIFIC__` / `__CUDA_ARCH_FAMILY_SPECIFIC__` for `sm_*a`):
/// only `__CUDA_ARCH__`. Keeping this list to guaranteed macros lets native
/// coverage reject version-specific macros that would silently evaluate to 0
/// on older toolkits.
pub const ARCHITECTURE_MACROS: [&str; 1] = ["__CUDA_ARCH__"];

/// [`ARCHITECTURE_MACROS`] as `sm_<architecture>`'s target defines them.
pub fn architecture_macros(architecture: u32) -> Vec<(&'static str, u32)> {
    vec![("__CUDA_ARCH__", architecture * 10)]
}

/// What one NVRTC compilation produced.
pub enum CompiledOutput {
    /// Native CUBIN bytes ready for `cuModuleLoadData`.
    Cubin(Vec<u8>),
    /// Forward-compatible PTX text to link into a native CUBIN through the
    /// CUDA driver's JIT (`compile_image`).
    Ptx(String),
}

/// A compiled NVRTC output and the formation that produced it.
pub struct Compiled {
    pub output: CompiledOutput,
    pub formation: Formation,
    /// Linker symbols in the same order as the requested name expressions.
    pub lowered_names: Vec<String>,
}

/// A CUBIN (or NUL-terminated PTX fallback image) and the formation that produced it.
pub struct Cubin {
    pub image: Vec<u8>,
    pub formation: Formation,
    /// Linker symbols in the same order as the requested name expressions.
    pub lowered_names: Vec<String>,
}

/// The formation NVRTC of the resolved directory applies for
/// `sm_<architecture>`, without compiling: what, with the source, determines
/// its output.
pub fn formation(architecture: u32) -> Result<Formation, NvrtcError> {
    let nvrtc = Nvrtc::get().map_err(NvrtcError::Unavailable)?;
    let supported = nvrtc.supported_architectures()?;
    let target = select_target(architecture, &supported).ok_or(
        NvrtcError::UnsupportedArchitecture {
            architecture,
            supported,
        },
    )?;
    Ok(Formation {
        release: nvrtc.release,
        target,
        options: COMPILE_OPTIONS,
    })
}

/// The architectures the NVRTC of the resolved directory compiles for.
pub fn supported_architectures() -> Result<Vec<u32>, NvrtcError> {
    Nvrtc::get()
        .map_err(NvrtcError::Unavailable)?
        .supported_architectures()
}

/// The `(major, minor)` release of the NVRTC of the resolved directory.
pub fn release() -> Result<(u32, u32), NvrtcError> {
    Nvrtc::get()
        .map(|nvrtc| nvrtc.release)
        .map_err(NvrtcError::Unavailable)
}

/// Compile `source` for `sm_<architecture>` with the NVRTC of the resolved
/// directory, producing either a direct CUBIN or forward-compatible baseline
/// PTX ([`CompiledOutput`]), requesting each kernel by a C++ name expression
/// (a plain `extern "C"` name or a template instance). NVRTC gives their
/// linker symbols back in request order; callers retain those symbols
/// alongside the image when keeping it.
///
/// The compile runs on the thread that asks for it. A compile allocates and
/// frees tens of megabytes of host heap, which an allocator keeps for the
/// thread that freed it, so whoever owns a span of formation owns the
/// threads it compiles on and returns what they freed when it is done
/// ([`seismic_native_target::workers::Workers`],
/// [`seismic_native_target::process::return_freed_pages`]): this module
/// starts no thread and keeps none.
pub fn compile_named(
    source: &str,
    name: &str,
    architecture: u32,
    expressions: &[&str],
) -> Result<Compiled, NvrtcError> {
    Nvrtc::get()
        .map_err(NvrtcError::Unavailable)?
        .compile(source, name, architecture, expressions)
}

/// Compile `source` to a loadable image for `sm_<architecture>` (a direct
/// CUBIN when NVRTC supports `architecture`, or NUL-terminated PTX when
/// targeting a newer architecture via PTX forward-compatibility).
pub fn compile_cubin_named(
    source: &str,
    name: &str,
    architecture: u32,
    expressions: &[&str],
) -> Result<Cubin, NvrtcError> {
    let compiled = compile_named(source, name, architecture, expressions)?;
    let image = match compiled.output {
        CompiledOutput::Cubin(image) => image,
        CompiledOutput::Ptx(ptx) => CString::new(ptx)
            .map_err(|_| NvrtcError::Compilation {
                log: "NVRTC PTX output contains an interior NUL byte".into(),
            })?
            .into_bytes_with_nul(),
    };
    Ok(Cubin {
        image,
        formation: compiled.formation,
        lowered_names: compiled.lowered_names,
    })
}

impl Nvrtc {
    fn compile(
        &self,
        source: &str,
        name: &str,
        architecture: u32,
        expressions: &[&str],
    ) -> Result<Compiled, NvrtcError> {
        let supported = self.supported_architectures()?;
        let formation_target = select_target(architecture, &supported).ok_or(
            NvrtcError::UnsupportedArchitecture {
                architecture,
                supported,
            },
        )?;
        self.compile_for_target(source, name, formation_target, expressions)
    }

    fn compile_for_target(
        &self,
        source: &str,
        name: &str,
        formation_target: FormationTarget,
        expressions: &[&str],
    ) -> Result<Compiled, NvrtcError> {
        let nvrtc = self;
        let source = CString::new(source).map_err(|_| NvrtcError::Compilation {
            log: "native source contains a NUL byte".into(),
        })?;
        let name = CString::new(name).map_err(|_| NvrtcError::Compilation {
            log: "native source name contains a NUL byte".into(),
        })?;
        let mut program: Program = std::ptr::null_mut();
        nvrtc.check(
            unsafe {
                (nvrtc.create)(
                    &mut program,
                    source.as_ptr(),
                    name.as_ptr(),
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                )
            },
            "program creation",
        )?;
        struct Owned<'a>(&'a Nvrtc, Program);
        impl Drop for Owned<'_> {
            fn drop(&mut self) {
                unsafe { (self.0.destroy)(&mut self.1) };
            }
        }
        let owned = Owned(nvrtc, program);
        let names = expressions
            .iter()
            .map(|expression| {
                CString::new(*expression).map_err(|_| NvrtcError::Compilation {
                    log: "native kernel name expression contains a NUL byte".into(),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        for expression in &names {
            nvrtc.check(
                unsafe { (nvrtc.add_name_expression)(owned.1, expression.as_ptr()) },
                "add name expression",
            )?;
        }
        let arch = CString::new(format!("-arch={}", formation_target.nvrtc_arch_flag()))
            .expect("no NUL");
        let fixed = COMPILE_OPTIONS
            .iter()
            .map(|option| CString::new(*option).expect("no NUL"))
            .collect::<Vec<_>>();
        let options = std::iter::once(arch.as_ptr())
            .chain(fixed.iter().map(|option| option.as_ptr()))
            .collect::<Vec<_>>();
        let status = unsafe { (nvrtc.compile)(owned.1, options.len() as c_int, options.as_ptr()) };
        if status != 0 {
            let mut size = 0usize;
            unsafe { (nvrtc.log_size)(owned.1, &mut size) };
            let mut log = vec![0u8; size.max(1)];
            unsafe { (nvrtc.log)(owned.1, log.as_mut_ptr().cast()) };
            let end = log.iter().position(|byte| *byte == 0).unwrap_or(log.len());
            return Err(NvrtcError::Compilation {
                log: format!(
                    "{}\n{}",
                    nvrtc.describe(status),
                    String::from_utf8_lossy(&log[..end])
                ),
            });
        }
        let lowered_names = names
            .iter()
            .map(|expression| {
                let mut lowered = std::ptr::null();
                nvrtc.check(
                    unsafe { (nvrtc.get_lowered_name)(owned.1, expression.as_ptr(), &mut lowered) },
                    "get lowered name",
                )?;
                if lowered.is_null() {
                    return Err(NvrtcError::Compilation {
                        log: "NVRTC returned a null lowered kernel name".into(),
                    });
                }
                Ok(unsafe { CStr::from_ptr(lowered) }
                    .to_string_lossy()
                    .into_owned())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let output = match formation_target {
            FormationTarget::Cubin { .. } => {
                let mut size = 0usize;
                nvrtc.check(
                    unsafe { (nvrtc.cubin_size)(owned.1, &mut size) },
                    "CUBIN size",
                )?;
                let mut image = vec![0u8; size];
                nvrtc.check(
                    unsafe { (nvrtc.cubin)(owned.1, image.as_mut_ptr().cast()) },
                    "CUBIN",
                )?;
                CompiledOutput::Cubin(image)
            }
            FormationTarget::Ptx { .. } => {
                let mut size = 0usize;
                nvrtc.check(
                    unsafe { (nvrtc.ptx_size)(owned.1, &mut size) },
                    "PTX size",
                )?;
                let mut buffer = vec![0u8; size.max(1)];
                nvrtc.check(
                    unsafe { (nvrtc.ptx)(owned.1, buffer.as_mut_ptr().cast()) },
                    "PTX",
                )?;
                let end = buffer
                    .iter()
                    .position(|byte| *byte == 0)
                    .unwrap_or(buffer.len());
                CompiledOutput::Ptx(String::from_utf8_lossy(&buffer[..end]).into_owned())
            }
        };
        // The compile holds its program and what it formed: a reading of
        // the footprint here is in the peak where the peak is of readings.
        if seismic_native_target::process::ProcessMemory::PEAK_IS_SAMPLED {
            seismic_native_target::process::ProcessMemory::footprint_now();
        }
        Ok(Compiled {
            output,
            lowered_names,
            formation: Formation {
                release: nvrtc.release,
                target: formation_target,
                options: COMPILE_OPTIONS,
            },
        })
    }
}
