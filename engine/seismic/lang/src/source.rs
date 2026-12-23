//! Shared filesystem source collection and native-asset capture.
//!
//! A Metal, CUDA or Vulkan native asset may include library files written for
//! its backend (`.h` Metal, `.cuh` CUDA, `.glsl` Vulkan): `#include "<path>"`,
//! resolved relative to the file containing the directive, whose canonical
//! target must lie inside one of the load's source roots. Capture inlines each
//! included file once, at its first directive, so the captured asset (and with
//! it the checked bundle and every identity derived from it) contains exactly
//! the text that is compiled. Vendor and system headers, absolute paths and
//! files outside the source roots are rejected.
//!
//! `#include <seismic/<name>>` names a file of Seismic's native library for the
//! asset's backend (`seismic_native_library::NATIVE_LIBRARY`): dense element
//! types, packed weight decoders, weight slot bindings and slab address
//! helpers, owned by Seismic because Seismic owns representation and storage
//! binding semantics. Library files are supplied via [`NativeAssets::All`],
//! inlined once like any include, and may include only other library files.
use crate::checked::{
    CheckFailure, CheckedModule, NativeImplementation, SourceError, SourceFile, SourceSet,
    check_source_cpu_only, check_source_with,
};
use std::borrow::Cow;
use crate::ids::EntryId;
use crate::registry::BackendName;
use std::path::{Path, PathBuf};

/// The extension of a relative include that every GPU backend's assets admit:
/// a header written in the language MSL, CUDA C++ and GLSL have in common,
/// over definitions each backend's including files provide.
const SHARED_EXTENSION: &str = "hpp";

/// How source loading handles native implementation assets.
#[derive(Clone, Copy, Debug)]
pub enum NativeAssets<'a> {
    /// Capture and expand every backend's native assets, resolving
    /// `#include <seismic/…>` against the given embedded GPU native library
    /// (`seismic_native_library::NATIVE_LIBRARY`).
    All(&'a [(&'static str, &'static str)]),
    /// Capture only CPU native assets; skip reading and expanding GPU shader
    /// assets (for contract, CPU-only, and facade codegen).
    CpuOnly,
}

#[derive(Debug)]
pub enum LoadError {
    Io(std::io::Error),
    Source(SourceError),
    Invalid(String),
    NativeInclude(NativeIncludeError),
}
impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => e.fmt(f),
            Self::Source(e) => e.fmt(f),
            Self::Invalid(e) => e.fmt(f),
            Self::NativeInclude(e) => e.fmt(f),
        }
    }
}
impl std::error::Error for LoadError {}
impl From<std::io::Error> for LoadError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// A rejected `#include` directive in a native asset or an included file.
#[derive(Debug)]
pub struct NativeIncludeError {
    /// The file containing the directive.
    pub path: PathBuf,
    /// One-based line of the directive.
    pub line: usize,
    pub directive: String,
    pub reason: NativeIncludeReason,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeIncludeReason {
    /// `#include <…>` other than `<seismic/…>`: vendor and system headers are
    /// not part of the packaged runtime; the generated prefix provides the
    /// toolchain header.
    System,
    /// A relative include inside a Seismic library file, which may include
    /// only other library files.
    LibraryRelative,
    /// Not a `#include "…"` directive (`#import`, macro-expanded, …).
    Malformed,
    /// An absolute path: includes are relative to the including file.
    Absolute,
    /// A path without the backend's library extension.
    Extension,
    /// The resolved file lies outside every source root of the load.
    OutsideSourceRoots,
    /// The named file does not exist or is not readable.
    Missing,
}

impl std::fmt::Display for NativeIncludeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let reason = match self.reason {
            NativeIncludeReason::System => {
                "vendor and system headers are not admitted; `<seismic/…>` names Seismic's native library"
            }
            NativeIncludeReason::LibraryRelative => {
                "a Seismic library file may include only `<seismic/…>` files"
            }
            NativeIncludeReason::Malformed => {
                "only `#include \"<relative path>\"` directives are admitted"
            }
            NativeIncludeReason::Absolute => "include paths are relative to the including file",
            NativeIncludeReason::Extension => {
                "only `.h` (Metal), `.cuh` (CUDA) or `.glsl` (Vulkan) files of the asset's backend, or `.hpp` files the GPU backends share (relative includes), may be included"
            }
            NativeIncludeReason::OutsideSourceRoots => {
                "the included file lies outside the build's source roots"
            }
            NativeIncludeReason::Missing => {
                "the included file does not exist (in the source roots or Seismic's native library)"
            }
        };
        write!(
            f,
            "native include {}:{}: `{}`: {reason}",
            self.path.display(),
            self.line,
            self.directive.trim()
        )
    }
}

/// One authored file of a captured native asset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeAssetFile {
    pub path: PathBuf,
    pub text: String,
}

/// The files behind one captured native asset: the asset, the authored files
/// it includes, and the Seismic library files it includes (each transitively,
/// in first-inclusion order).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapturedAsset {
    pub entry: EntryId,
    pub backend: BackendName,
    pub asset: NativeAssetFile,
    pub includes: Vec<NativeAssetFile>,
    /// Names in [`NATIVE_LIBRARY`]; embedded, so not filesystem dependencies.
    pub library: Vec<&'static str>,
}

impl CapturedAsset {
    /// Every file the captured asset was built from.
    pub fn paths(&self) -> impl Iterator<Item = &Path> {
        std::iter::once(self.asset.path.as_path())
            .chain(self.includes.iter().map(|file| file.path.as_path()))
    }
}

/// A checked module loaded from the filesystem.
pub struct Loaded {
    pub module: CheckedModule,
    /// The `.seismic` files, canonical and sorted.
    pub sources: Vec<PathBuf>,
    pub assets: Vec<CapturedAsset>,
}

impl Loaded {
    /// Every file the module depends on: sources, assets and includes.
    pub fn dependencies(&self) -> impl Iterator<Item = &Path> {
        self.sources
            .iter()
            .map(PathBuf::as_path)
            .chain(self.assets.iter().flat_map(CapturedAsset::paths))
    }
}

pub fn collect(path: &Path, files: &mut Vec<PathBuf>) -> Result<(), LoadError> {
    let meta = std::fs::metadata(path)?;
    if meta.is_file() {
        if path.extension().is_none_or(|e| e != "seismic") {
            return Err(LoadError::Invalid(format!(
                "{} is not a .seismic source",
                path.display()
            )));
        }
        files.push(path.canonicalize()?);
    } else if meta.is_dir() {
        for child in std::fs::read_dir(path)? {
            let child = child?;
            let kind = child.file_type()?;
            if kind.is_symlink() {
                continue;
            }
            if kind.is_dir() || child.path().extension().is_some_and(|e| e == "seismic") {
                collect(&child.path(), files)?;
            }
        }
    } else {
        return Err(LoadError::Invalid(format!(
            "{} is not a file or directory",
            path.display()
        )));
    }
    Ok(())
}

pub fn load(
    paths: &[PathBuf],
    mut prelude: SourceSet,
    native_assets: NativeAssets<'_>,
) -> Result<Loaded, LoadError> {
    if paths.is_empty() && prelude.files().is_empty() {
        return Err(LoadError::Invalid("no source paths provided".into()));
    }
    let mut files = Vec::new();
    for path in paths {
        collect(path, &mut files)?;
    }
    files.sort();
    files.dedup();
    if files.is_empty() && prelude.files().is_empty() {
        return Err(LoadError::Invalid("no .seismic files found".into()));
    }
    let roots = source_roots(paths)?;
    for path in &files {
        // Store checkout-independent logical relative paths so identical trees
        // in different directories produce byte-identical checked bundles and
        // identical bundle/build identities. When multiple roots are given,
        // prefix with the root index so paths across roots never collide.
        let logical = roots
            .iter()
            .enumerate()
            .find_map(|(idx, root)| {
                let rel = path.strip_prefix(root).ok()?;
                let rel = dunce::simplified(rel).to_string_lossy().replace('\\', "/");
                Some(if roots.len() > 1 {
                    format!("root{idx}/{rel}")
                } else {
                    rel
                })
            })
            .unwrap_or_else(|| dunce::simplified(path).to_string_lossy().replace('\\', "/"));
        prelude.push(SourceFile {
            path: logical,
            text: std::fs::read_to_string(path)?,
        });
    }
    let (module, assets) = check_with_assets(prelude, None, &roots, native_assets)?;
    Ok(Loaded {
        module,
        sources: files,
        assets,
    })
}

/// The directories native includes may resolve into: each source directory,
/// and the containing directory of each source file, canonical.
pub fn source_roots(paths: &[PathBuf]) -> Result<Vec<PathBuf>, LoadError> {
    let mut roots = Vec::new();
    for path in paths {
        let path = path.canonicalize()?;
        let root = if path.is_dir() {
            path
        } else {
            path.parent()
                .expect("a canonical file path has a parent directory")
                .to_path_buf()
        };
        if !roots.contains(&root) {
            roots.push(root);
        }
    }
    Ok(roots)
}

/// Check `sources`, reading each native implementation's asset from the
/// file it declares, includes inlined: the module, and the files each asset
/// was built from. `base` is required for native assets in an inline source
/// snapshot. `roots` bound where native includes may resolve (see
/// [`source_roots`]).
pub fn check_with_assets(
    sources: SourceSet,
    base: Option<&Path>,
    roots: &[PathBuf],
    native_assets: NativeAssets<'_>,
) -> Result<(CheckedModule, Vec<CapturedAsset>), LoadError> {
    let mut captured = Vec::new();
    let result = match native_assets {
        NativeAssets::All(library) => check_source_with(
            sources,
            &mut |_entry: &str, native: &NativeImplementation| -> Result<_, LoadError> {
                let ReadAsset { source, files } = read_asset(native, base, roots, library)?;
                captured.push(files);
                Ok(Some(Cow::Owned(source)))
            },
        ),
        NativeAssets::CpuOnly => check_source_cpu_only(
            sources,
            &mut |_entry: &str, native: &NativeImplementation| -> Result<_, LoadError> {
                let ReadAsset { source, files } = read_asset(native, base, roots, &[])?;
                captured.push(files);
                Ok(Some(Cow::Owned(source)))
            },
        ),
    };
    let module = result.map_err(|failure| match failure {
        CheckFailure::Source(error) => LoadError::Source(error),
        CheckFailure::Read(error) => error,
    })?;
    Ok((module, captured))
}

/// `sources` checked with each native implementation's source read from
/// `directory`, where the declarations' relative paths name them and their
/// includes resolve: what a test of sources it holds in memory checks.
pub fn check_beside(
    sources: SourceSet,
    directory: &Path,
    native_assets: NativeAssets<'_>,
) -> Result<CheckedModule, LoadError> {
    let directory = directory.canonicalize()?;
    check_with_assets(
        sources,
        Some(&directory),
        std::slice::from_ref(&directory),
        native_assets,
    )
    .map(|(module, _)| module)
}

/// A native asset read from its file: its source with every include
/// inlined, and the files it was built from.
struct ReadAsset {
    source: String,
    files: CapturedAsset,
}

/// Read `native`'s asset: its declaring file's directory (or `base`, for an
/// inline source snapshot) joined with its source path.
fn read_asset(
    native: &NativeImplementation,
    base: Option<&Path>,
    roots: &[PathBuf],
    native_library: &[(&'static str, &'static str)],
) -> Result<ReadAsset, LoadError> {
    let declaring = Path::new(&native.declared_in);
    let resolved_parent: PathBuf;
    let root = match base {
        Some(base) => base,
        None if declaring.is_absolute() => declaring.parent().expect("absolute source parent"),
        None => {
            let resolved = if roots.len() > 1 {
                native
                    .declared_in
                    .strip_prefix("root")
                    .and_then(|rest| rest.split_once('/'))
                    .and_then(|(idx, rel)| idx.parse::<usize>().ok().map(|i| (i, rel)))
                    .and_then(|(i, rel)| roots.get(i).map(|r| r.join(rel)))
                    .filter(|p| p.is_file())
            } else {
                roots.first().map(|r| r.join(declaring)).filter(|p| p.is_file())
            };
            resolved_parent = resolved
                .and_then(|p| p.parent().map(Path::to_path_buf))
                .ok_or_else(|| LoadError::Invalid("inline native assets require base_dir".into()))?;
            &resolved_parent
        }
    };
    let path = root.join(&native.source_path).canonicalize()?;
    let asset = NativeAssetFile {
        text: std::fs::read_to_string(&path)?,
        path,
    };
    // CPU assets are Rust and have no include set.
    let expansion = match native.backend {
        BackendName::Cpu => Expanded {
            source: asset.text.clone(),
            includes: Vec::new(),
            library: Vec::new(),
        },
        BackendName::Metal => expand_includes(&asset, "h", roots, native_library)?,
        BackendName::Cuda => expand_includes(&asset, "cuh", roots, native_library)?,
        BackendName::Vulkan => expand_includes(&asset, "glsl", roots, native_library)?,
    };
    Ok(ReadAsset {
        source: expansion.source,
        files: CapturedAsset {
            entry: native.entry,
            backend: native.backend,
            asset,
            includes: expansion.includes,
            library: expansion.library,
        },
    })
}

/// Expand every include of `asset` against `roots` and `native_library`,
/// returning `(expanded_source, included_files, included_library_names)`.
#[doc(hidden)]
pub fn expand_includes_with_library(
    asset: &NativeAssetFile,
    extension: &'static str,
    roots: &[PathBuf],
    native_library: &[(&'static str, &'static str)],
) -> Result<(String, Vec<NativeAssetFile>, Vec<&'static str>), LoadError> {
    let Expanded {
        source,
        includes,
        library,
    } = expand_includes(asset, extension, roots, native_library)?;
    Ok((source, includes, library))
}

/// An asset's source with every include inlined, and the files inlined.
#[derive(Debug)]
struct Expanded {
    source: String,
    includes: Vec<NativeAssetFile>,
    library: Vec<&'static str>,
}

/// Inlines every include of a Metal, CUDA or Vulkan asset, each file once at
/// its first directive (later directives naming it expand to an empty line).
/// `#line` markers keep toolchain diagnostics attributed to the authored
/// files; their labels are paths relative to the asset's directory (library
/// files: `seismic/<name>`), so the expansion is host-independent.
fn expand_includes(
    asset: &NativeAssetFile,
    extension: &'static str,
    roots: &[PathBuf],
    native_library: &[(&'static str, &'static str)],
) -> Result<Expanded, LoadError> {
    let directory = asset
        .path
        .parent()
        .expect("a canonical asset path has a parent directory");
    let label = asset
        .path
        .file_name()
        .expect("a canonical asset path names a file")
        .to_string_lossy()
        .into_owned();
    let mut expansion = Expansion {
        asset_directory: directory,
        extension,
        roots,
        native_library,
        includes: Vec::new(),
        library: Vec::new(),
    };
    let source = expansion.expand(&asset.path, &label, &asset.text, false)?;
    Ok(Expanded {
        source,
        includes: expansion.includes,
        library: expansion.library,
    })
}

struct Expansion<'a> {
    asset_directory: &'a Path,
    extension: &'static str,
    roots: &'a [PathBuf],
    native_library: &'a [(&'static str, &'static str)],
    includes: Vec<NativeAssetFile>,
    library: Vec<&'static str>,
}

/// What an include directive names.
enum Include {
    /// A path relative to the including file.
    Relative(String),
    /// A file of [`NATIVE_LIBRARY`]: its name and text.
    Library(&'static str, &'static str),
}

/// `to` relative to the directory `from`, with `/` separators. Both are
/// canonical.
fn relative_label(from: &Path, to: &Path) -> String {
    let from: Vec<_> = from.components().collect();
    let to: Vec<_> = to.components().collect();
    let shared = from
        .iter()
        .zip(&to)
        .take_while(|(left, right)| left == right)
        .count();
    std::iter::repeat_n("..".to_owned(), from.len() - shared)
        .chain(
            to[shared..]
                .iter()
                .map(|component| component.as_os_str().to_string_lossy().into_owned()),
        )
        .collect::<Vec<_>>()
        .join("/")
}

impl Expansion<'_> {
    /// `in_library`: `text` is a Seismic library file, whose `path` is only a
    /// diagnostic label.
    fn expand(
        &mut self,
        path: &Path,
        label: &str,
        text: &str,
        in_library: bool,
    ) -> Result<String, LoadError> {
        let mut out = String::with_capacity(text.len());
        for (index, line) in text.split_inclusive('\n').enumerate() {
            let Some(directive) = include_directive(line) else {
                out.push_str(line);
                continue;
            };
            let failure = |reason| {
                LoadError::NativeInclude(NativeIncludeError {
                    path: path.to_path_buf(),
                    line: index + 1,
                    directive: line.trim_end().to_owned(),
                    reason,
                })
            };
            let target = match self.resolve(directive).map_err(failure)? {
                Include::Library(name, library_text) => {
                    if !self.library.contains(&name) {
                        self.library.push(name);
                        let library_label = format!("seismic/{name}");
                        out.push_str(&format!("#line 1 \"{library_label}\"\n"));
                        out.push_str(&self.expand(
                            &PathBuf::from(format!("<seismic>/{name}")),
                            &library_label,
                            library_text,
                            true,
                        )?);
                        if !out.ends_with('\n') {
                            out.push('\n');
                        }
                        out.push_str(&format!("#line {} \"{label}\"\n", index + 2));
                    } else {
                        out.push('\n');
                    }
                    continue;
                }
                Include::Relative(_) if in_library => {
                    return Err(failure(NativeIncludeReason::LibraryRelative));
                }
                Include::Relative(target) => target,
            };
            let directory = path
                .parent()
                .expect("a canonical native file path has a parent directory");
            let included = directory
                .join(&target)
                .canonicalize()
                .map_err(|_| failure(NativeIncludeReason::Missing))?;
            // Canonical: `..` and symlinks are followed before the boundary check.
            if !self.roots.iter().any(|root| included.starts_with(root)) {
                return Err(failure(NativeIncludeReason::OutsideSourceRoots));
            }
            if self.includes.iter().any(|file| file.path == included) {
                out.push('\n');
                continue;
            }
            let text = std::fs::read_to_string(&included)
                .map_err(|_| failure(NativeIncludeReason::Missing))?;
            self.includes.push(NativeAssetFile {
                path: included.clone(),
                text: text.clone(),
            });
            let included_label = relative_label(self.asset_directory, &included);
            out.push_str(&format!("#line 1 \"{included_label}\"\n"));
            out.push_str(&self.expand(&included, &included_label, &text, false)?);
            if !out.ends_with('\n') {
                out.push('\n');
            }
            out.push_str(&format!("#line {} \"{label}\"\n", index + 2));
        }
        Ok(out)
    }

    /// What a directive names: a relative path, or a Seismic library file.
    fn resolve(&self, directive: &str) -> Result<Include, NativeIncludeReason> {
        let Some(operand) = directive.strip_prefix("include") else {
            return Err(NativeIncludeReason::Malformed);
        };
        if !operand.starts_with(char::is_whitespace) && !operand.starts_with(['"', '<']) {
            return Err(NativeIncludeReason::Malformed);
        }
        let operand = operand.trim();
        let (target, rest, angled) = if let Some(angled) = operand.strip_prefix('<') {
            let Some((target, rest)) = angled.split_once('>') else {
                return Err(NativeIncludeReason::Malformed);
            };
            (target, rest, true)
        } else if let Some(quoted) = operand.strip_prefix('"') {
            let Some((target, rest)) = quoted.split_once('"') else {
                return Err(NativeIncludeReason::Malformed);
            };
            (target, rest, false)
        } else {
            return Err(NativeIncludeReason::Malformed);
        };
        let rest = rest.trim();
        if !(rest.is_empty() || rest.starts_with("//")) {
            return Err(NativeIncludeReason::Malformed);
        }
        if target.is_empty() {
            return Err(NativeIncludeReason::Malformed);
        }
        let extension_of = |name: &str| {
            Path::new(name)
                .extension()
                .and_then(|extension| extension.to_str())
                .map(str::to_owned)
        };
        if angled {
            let Some(name) = target.strip_prefix("seismic/") else {
                return Err(NativeIncludeReason::System);
            };
            if extension_of(name).as_deref() != Some(self.extension) {
                return Err(NativeIncludeReason::Extension);
            }
            return self
                .native_library
                .iter()
                .find(|(library_name, _)| *library_name == name)
                .map(|(library_name, text)| Include::Library(library_name, text))
                .ok_or(NativeIncludeReason::Missing);
        }
        if Path::new(target).is_absolute() {
            return Err(NativeIncludeReason::Absolute);
        }
        // The asset's backend's own files, and the headers written in the
        // language the GPU backends share.
        let extension = extension_of(target);
        let shared = matches!(self.extension, "h" | "cuh" | "glsl") && extension.as_deref() == Some(SHARED_EXTENSION);
        if extension.as_deref() != Some(self.extension) && !shared {
            return Err(NativeIncludeReason::Extension);
        }
        Ok(Include::Relative(target.to_owned()))
    }
}

/// The text after `#` of an include-like preprocessor directive.
fn include_directive(line: &str) -> Option<&str> {
    let directive = line.trim_start().strip_prefix('#')?.trim_start();
    ["include", "import"]
        .iter()
        .any(|keyword| directive.starts_with(keyword))
        .then_some(directive)
}
