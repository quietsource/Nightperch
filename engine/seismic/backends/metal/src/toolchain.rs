//! Metal's program toolchain.
//!
//! Compiling a program compiles its source once, with an explicit
//! instantiation for each entry that names a template instance, and forms
//! the pipeline of each entry as any Metal pipeline is formed. Its artifact
//! is made off that path: each pipeline added to a binary archive, formed
//! from the archive alone to prove it serves it, and the archive
//! serialized. The serialized archive holds the library's functions and
//! the pipelines' device code, so a later process opens it, in place where
//! the store keeps it in a file, as both the library and the archive and
//! forms every pipeline from it, compiling nothing. Bytes the OS does not open as an archive, or a pipeline the
//! archive does not serve, are declined rather than compiled: a miss,
//! which the former compiles and stores again.

use crate::direct::DirectPipeline;
use crate::device_info::{LanguageVersion, MetalDeviceInfo};
use crate::{DeviceHandle, MetalDevice};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSError, NSString, NSURL};
use objc2_metal::{
    MTLBinaryArchive, MTLBinaryArchiveDescriptor, MTLComputePipelineDescriptor,
    MTLComputePipelineState, MTLDevice, MTLFunction, MTLLibrary, MTLPipelineOption,
};
use seismic_native_target::{
    Artifact, Declined, HeldFile, NativeCompilationError, ProgramEntry, ProgramSource, ProgramStatistic,
    Toolchain, ToolchainIdentity,
};

pub struct MetalToolchain {
    device: MetalDevice,
    identity: ToolchainIdentity,
    language: LanguageVersion,
}

impl MetalToolchain {
    pub fn new(device: MetalDevice, specs: &MetalDeviceInfo) -> Self {
        Self {
            device,
            language: specs.language,
            identity: ToolchainIdentity {
                namespace: "metal",
                material: material(specs.operating_system(), specs.language),
                stored: format!("{};build {FORMATION_BUILD}", specs.architecture),
            },
        }
    }
}

/// This build's formation code ([`build.rs`](../build.rs)), its compile
/// options among it: part of every stored artifact's key, never of
/// tuning's, with the device's GPU architecture, which the compiled
/// pipelines are code for.
pub const FORMATION_BUILD: &str = env!("SEISMIC_FORMATION_BUILD");

/// Everything besides the source and this build that determines a
/// formation: the OS build, which ships the Metal compiler, and the
/// language version compiled to.
pub fn material(operating_system: &str, language: LanguageVersion) -> String {
    format!("metal;{operating_system};msl-{}", language.label())
}

/// The function name of an entry: a plain kernel name as is, a template
/// instance `kernel<16, 2>` as `kernel$16_2`.
fn host_name(symbol: &str) -> String {
    match symbol.split_once('<') {
        Some((kernel, arguments)) => format!(
            "{kernel}${}",
            arguments
                .trim_end_matches('>')
                .split(',')
                .map(str::trim)
                .collect::<Vec<_>>()
                .join("_")
        ),
        None => symbol.to_owned(),
    }
}

/// A Metal program's artifact: the file of the serialized binary archive
/// of its compile, which holds the library's functions and every
/// pipeline's device code. Metal opens an archive by path alone.
pub struct MetalArchive(ArchiveFile);

impl Artifact for MetalArchive {
    const ENCODING: u32 = 3;
    const IN_PLACE: bool = true;

    /// Any bytes: whether they are an archive that serves the program is
    /// learned by loading them, and bytes that are not are a miss. The
    /// store's file of them is opened in place, held while the archive
    /// lives, so Metal finds it at its path whenever it opens it; without
    /// one, they are written to a file of their own.
    fn decode(bytes: &[u8], file: Option<HeldFile>) -> Option<Self> {
        if let Some(held) = file {
            return Some(Self(ArchiveFile::Stored(held)));
        }
        let file = ArchiveFile::temporary();
        std::fs::write(file.path(), bytes).ok()?;
        Some(Self(file))
    }
}

impl Toolchain for MetalToolchain {
    type Artifact = MetalArchive;
    type Program = Vec<DirectPipeline>;
    type Pending = Formed;

    fn identity(&self) -> &ToolchainIdentity {
        &self.identity
    }

    /// The program of `source`'s entries, its pipelines formed as any
    /// Metal pipeline is (the OS's shader cache serves what it holds), and
    /// what each was formed of, which [`Toolchain::artifact`] archives off
    /// this path: archiving and serializing took ~40 ms a program on an M4
    /// Pro (2026-11-13), as much as a third of a cold compile, and the
    /// program needs none of it.
    fn compile(
        &self,
        source: &ProgramSource,
    ) -> Result<(Formed, Vec<DirectPipeline>), NativeCompilationError> {
        crate::try_pooled(|| {
            let functions = form_functions(self.device.handle(), source, &source.entries, self.language)?;
            let mut formed = Vec::new();
            let program = self.pipelines(&functions, &source.entries, None, &mut formed)?.ok_or_else(|| {
                NativeCompilationError::MalformedToolchainOutput("a compiled pipeline does not form".into())
            })?;
            Ok((Formed(formed), program))
        })
        .map_err(|error| {
            NativeCompilationError::ToolchainFailure(format!(
                "Metal compilation threw an Objective-C exception: {error}"
            ))
        })?
    }

    /// The binary archive of every pipeline a compile formed, serialized:
    /// each pipeline added, then formed from the archive alone
    /// (`FailOnBinaryArchiveMiss`), so no archive is stored that a load would
    /// have to compile.
    fn artifact(&self, formed: Formed) -> Result<Vec<u8>, NativeCompilationError> {
        crate::try_pooled(|| {
            let device = self.device.handle().raw();
            let archive = device
                .newBinaryArchiveWithDescriptor_error(&MTLBinaryArchiveDescriptor::new())
                .map_err(failure)?;
            let archives = NSArray::from_retained_slice(std::slice::from_ref(&archive));
            for (function, threads) in &formed.0 {
                let descriptor = pipeline_descriptor(function, *threads);
                archive.addComputePipelineFunctionsWithDescriptor_error(&descriptor).map_err(failure)?;
                descriptor.setBinaryArchives(Some(&archives));
                device
                    .newComputePipelineStateWithDescriptor_options_reflection_error(
                        &descriptor,
                        MTLPipelineOption::FailOnBinaryArchiveMiss,
                        None,
                    )
                    .map_err(|_| {
                        NativeCompilationError::MalformedToolchainOutput(
                            "a binary archive does not serve a pipeline just added to it".into(),
                        )
                    })?;
            }
            let file = ArchiveFile::temporary();
            archive.serializeToURL_error(&file.url()).map_err(failure)?;
            std::fs::read(file.path()).map_err(|error| {
                NativeCompilationError::ToolchainFailure(format!("reading the serialized archive: {error}"))
            })
        })
        .map_err(|error| {
            NativeCompilationError::ToolchainFailure(format!(
                "Metal binary archive creation threw an Objective-C exception: {error}"
            ))
        })?
    }

    /// `entries`' pipelines from `artifact`, opened as their library and as
    /// the archive of their device code; declined where it does not serve
    /// them without compiling.
    fn load(&self, artifact: &MetalArchive, entries: &[ProgramEntry]) -> Result<Vec<DirectPipeline>, Declined> {
        crate::try_pooled(|| {
            let device = self.device.handle().raw();
            let url = artifact.0.url();
            let descriptor = MTLBinaryArchiveDescriptor::new();
            descriptor.setUrl(Some(&url));
            let archive = device
                .newBinaryArchiveWithDescriptor_error(&descriptor)
                .map_err(|error| Declined(format!("the OS does not open the bytes as a binary archive: {error}")))?;
            let library = device
                .newLibraryWithURL_error(&url)
                .map_err(|error| Declined(format!("the OS does not open the bytes as a library: {error}")))?;
            let functions = entries
                .iter()
                .map(|entry| {
                    library
                        .newFunctionWithName(&NSString::from_str(&host_name(&entry.symbol)))
                        .ok_or_else(|| Declined(format!("the archive's library holds no `{}`", entry.symbol)))
                })
                .collect::<Result<Vec<_>, _>>()?;
            self.pipelines(&functions, entries, Some(&archive), &mut Vec::new())?
                .ok_or_else(|| Declined("the archive does not serve a pipeline without compiling".into()))
        })
        .map_err(|error| {
            Declined(format!(
                "Metal binary archive load threw an Objective-C exception: {error}"
            ))
        })?
    }

    /// Metal's compiler reports nothing of a pipeline.
    fn statistics(_: &Vec<DirectPipeline>, _: usize) -> &[ProgramStatistic] {
        &[]
    }
}

fn failure(error: Retained<NSError>) -> NativeCompilationError {
    NativeCompilationError::ToolchainFailure(error.to_string())
}

/// What each pipeline of a compile was formed of: its function, and the
/// threads a group of it was formed to admit where its launch needed more
/// than the function's own pipeline does.
pub struct Formed(Vec<(Retained<ProtocolObject<dyn MTLFunction>>, Option<u64>)>);

// Functions are immutable once formed, and documented as thread-safe.
unsafe impl Send for Formed {}

/// The descriptor of `function`'s pipeline, admitting `threads` a group
/// where given.
fn pipeline_descriptor(function: &ProtocolObject<dyn MTLFunction>, threads: Option<u64>) -> Retained<MTLComputePipelineDescriptor> {
    let descriptor = MTLComputePipelineDescriptor::new();
    descriptor.setComputeFunction(Some(function));
    if let Some(threads) = threads {
        descriptor.setMaxTotalThreadsPerThreadgroup(threads as usize);
    }
    descriptor
}

/// A file a binary archive is serialized to or opened from, which Metal
/// names by URL alone.
enum ArchiveFile {
    /// The store's own, held while this lives.
    Stored(HeldFile),
    /// One of its own, removed when dropped.
    Temporary(std::path::PathBuf),
}

impl ArchiveFile {
    fn temporary() -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        Self::Temporary(std::env::temp_dir().join(format!(
            "seismic-metal-{}-{}.metallib",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        )))
    }

    fn path(&self) -> &std::path::Path {
        match self {
            Self::Stored(held) => held.path(),
            Self::Temporary(path) => path,
        }
    }

    fn url(&self) -> Retained<NSURL> {
        NSURL::fileURLWithPath(&NSString::from_str(&self.path().to_string_lossy()))
    }
}

impl Drop for ArchiveFile {
    fn drop(&mut self) {
        if let Self::Temporary(path) = self {
            let _ = std::fs::remove_file(path);
        }
    }
}

impl MetalToolchain {
    /// The pipeline of each of `entries`, each function of `functions` in
    /// turn: formed as any Metal pipeline is, without `archive`, and from
    /// `archive` alone with it, never compiled (none when it does not serve
    /// one). What each pipeline was formed of is added to `shapes`.
    ///
    /// Each symbol's pipeline is formed once. An entry's group size is the
    /// one its launch declares: when register allocation left that pipeline
    /// admitting fewer threads, the entry gets a pipeline formed to admit
    /// them; otherwise it shares the symbol's.
    fn pipelines(
        &self,
        functions: &[Retained<ProtocolObject<dyn MTLFunction>>],
        entries: &[ProgramEntry],
        archive: Option<&Retained<ProtocolObject<dyn MTLBinaryArchive>>>,
        shapes: &mut Vec<(Retained<ProtocolObject<dyn MTLFunction>>, Option<u64>)>,
    ) -> Result<Option<Vec<DirectPipeline>>, NativeCompilationError> {
        let device = self.device.handle().raw();
        let archives = archive.map(|archive| NSArray::from_retained_slice(std::slice::from_ref(archive)));
        let mut form = |function: &Retained<ProtocolObject<dyn MTLFunction>>, threads: Option<u64>| {
            shapes.push((function.clone(), threads));
            match (&archives, threads) {
                (None, None) => device.newComputePipelineStateWithFunction_error(function).map(Some).map_err(failure),
                (None, Some(_)) => device
                    .newComputePipelineStateWithDescriptor_options_reflection_error(
                        &pipeline_descriptor(function, threads),
                        MTLPipelineOption::empty(),
                        None,
                    )
                    .map(Some)
                    .map_err(failure),
                (Some(archives), _) => {
                    let descriptor = pipeline_descriptor(function, threads);
                    descriptor.setBinaryArchives(Some(archives));
                    Ok(device
                        .newComputePipelineStateWithDescriptor_options_reflection_error(
                            &descriptor,
                            MTLPipelineOption::FailOnBinaryArchiveMiss,
                            None,
                        )
                        .ok())
                }
            }
        };
        let mut formed: Vec<(&str, Retained<ProtocolObject<dyn MTLComputePipelineState>>)> = Vec::new();
        let mut pipelines = Vec::with_capacity(entries.len());
        for (entry, function) in entries.iter().zip(functions) {
            let natural = match formed.iter().find(|(symbol, _)| *symbol == entry.symbol) {
                Some((_, state)) => state.clone(),
                None => {
                    let Some(state) = form(function, None)? else {
                        return Ok(None);
                    };
                    formed.push((&entry.symbol, state.clone()));
                    state
                }
            };
            let threads = entry
                .group_size
                .map(|size| size.iter().map(|&axis| u64::from(axis)).product::<u64>());
            let state = match threads {
                Some(threads) if (natural.maxTotalThreadsPerThreadgroup() as u64) < threads => {
                    let Some(state) = form(function, Some(threads))? else {
                        return Ok(None);
                    };
                    state
                }
                _ => natural,
            };
            pipelines.push(DirectPipeline::from_state(state));
        }
        Ok(Some(pipelines))
    }
}

/// The text of `source`'s library: its text with an explicit instantiation
/// for each entry that names a template instance.
fn library_text(source: &ProgramSource) -> String {
    let mut text = source.text.clone();
    let mut instantiated = Vec::new();
    for entry in &source.entries {
        // Entries of one template instance that differ only in group size
        // share its instantiation.
        if entry.symbol.contains('<') && !instantiated.contains(&&entry.symbol) {
            instantiated.push(&entry.symbol);
            text.push_str(&format!(
                "\ntemplate [[host_name(\"{}\")]] [[kernel]] decltype({symbol}) {symbol};\n",
                host_name(&entry.symbol),
                symbol = entry.symbol
            ));
        }
    }
    text
}

/// `source`'s library ([`library_text`]) and the function of each of
/// `entries`, entries of `source`, in their order: everything a Metal
/// program is formed from before its pipelines, and what
/// [`MetalToolchain::compile`] forms them of. Outside the toolchain it is
/// the offline coverage check's compile-only formation (whether a program
/// forms, no pipelines), which the closed exemption list names.
pub fn form_functions(
    device: &DeviceHandle,
    source: &ProgramSource,
    entries: &[ProgramEntry],
    language: LanguageVersion,
) -> Result<Vec<Retained<ProtocolObject<dyn MTLFunction>>>, NativeCompilationError> {
    let text = library_text(source);
    crate::try_pooled(|| {
        let options = crate::profile::compile_options(language)
            .map_err(NativeCompilationError::ToolchainFailure)?;
        let library = device
            .raw()
            .newLibraryWithSource_options_error(&NSString::from_str(&text), Some(&options))
            .map_err(|error| NativeCompilationError::ToolchainFailure(error.to_string()))?;
        entries
            .iter()
            .map(|entry| {
                let name = host_name(&entry.symbol);
                library
                    .newFunctionWithName(&NSString::from_str(&name))
                    .ok_or_else(|| {
                        NativeCompilationError::MalformedToolchainOutput(format!(
                            "Metal library does not define kernel `{name}`"
                        ))
                    })
            })
            .collect()
    })
    .map_err(|error| {
        NativeCompilationError::ToolchainFailure(format!(
            "Metal library compilation threw an Objective-C exception: {error}"
        ))
    })?
}
