//! Seismic's embedded GPU native shader library (`<seismic/*.h>`,
//! `<seismic/*.cuh>`, `<seismic/*.glsl>`) and pre-rendered lookup tables
//! (`VULKAN_TABLES`, `VULKAN_TABLES_LAYOUT`).
//!
//! Kept in its own crate apart from `seismic-lang` so editing GPU shader
//! headers never forces recompiling `seismic-lang`, `seismic-native-cpu`,
//! `seismic-build`, or `perchcore-kernels-cpu`.

use seismic_lang::checked::{CheckedModule, SourceSet};
use seismic_lang::source::{CapturedAsset, LoadError, Loaded, NativeAssets};
use std::path::{Path, PathBuf};

/// Seismic's native library: `(name, text)`, included as `<seismic/<name>>`. A
/// name's extension selects its backend (`.h` Metal, `.cuh` CUDA, `.glsl`
/// Vulkan).
pub const NATIVE_LIBRARY: &[(&str, &str)] = &[
    ("element.h", include_str!("../metal/element.h")),
    ("coherent.h", include_str!("../metal/coherent.h")),
    ("packets.h", include_str!("../metal/packets.h")),
    ("gather.h", include_str!("../metal/gather.h")),
    ("slab.h", include_str!("../metal/slab.h")),
    ("forms.h", include_str!("../metal/forms.h")),
    ("activation.h", include_str!("../metal/activation.h")),
    ("repack.h", include_str!("../metal/repack.h")),
    ("producers.h", include_str!(concat!(env!("OUT_DIR"), "/producers.h"))),
    ("tables.h", include_str!(concat!(env!("OUT_DIR"), "/tables.h"))),
    ("element.cuh", include_str!("../cuda/element.cuh")),
    ("packets.cuh", include_str!("../cuda/packets.cuh")),
    ("slab.cuh", include_str!("../cuda/slab.cuh")),
    ("producers.cuh", include_str!(concat!(env!("OUT_DIR"), "/producers.cuh"))),
    ("tables.cuh", include_str!(concat!(env!("OUT_DIR"), "/tables.cuh"))),
    ("rows16.cuh", include_str!("../cuda/rows16.cuh")),
    ("gather.cuh", include_str!("../cuda/gather.cuh")),
    ("activation.cuh", include_str!("../cuda/activation.cuh")),
    ("repack.cuh", include_str!("../cuda/repack.cuh")),
    ("element.glsl", include_str!("../vulkan/element.glsl")),
    ("packets.glsl", include_str!("../vulkan/packets.glsl")),
    ("slab.glsl", include_str!("../vulkan/slab.glsl")),
    ("activation.glsl", include_str!("../vulkan/activation.glsl")),
    ("repack.glsl", include_str!("../vulkan/repack.glsl")),
    ("producers.glsl", include_str!(concat!(env!("OUT_DIR"), "/producers.glsl"))),
];

/// The layout of the Vulkan tables buffer (`seismic_tables_t`), the
/// bindings of its tables and each grid's and codebook's words: every Vulkan
/// program's prefix holds it, after the push constant `seismic_tables` its
/// arrays are read at.
pub const VULKAN_TABLES_LAYOUT: &str = include_str!(concat!(env!("OUT_DIR"), "/tables.glsl"));

/// The bytes of the Vulkan tables buffer, whose layout
/// [`VULKAN_TABLES_LAYOUT`] declares: a Vulkan device holds them read-only
/// at the push constant `seismic_tables`.
pub const VULKAN_TABLES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tables.bin"));

/// Load and check `.seismic` sources from `paths`, expanding all native
/// assets against [`NATIVE_LIBRARY`].
pub fn load(paths: &[PathBuf], prelude: SourceSet) -> Result<Loaded, LoadError> {
    seismic_lang::source::load(paths, prelude, NativeAssets::All(NATIVE_LIBRARY))
}

/// Check `sources`, expanding all native assets against [`NATIVE_LIBRARY`].
pub fn check_with_assets(
    sources: SourceSet,
    base: Option<&Path>,
    roots: &[PathBuf],
) -> Result<(CheckedModule, Vec<CapturedAsset>), LoadError> {
    seismic_lang::source::check_with_assets(sources, base, roots, NativeAssets::All(NATIVE_LIBRARY))
}

/// Check `sources` with native assets read from `directory`, expanding
/// against [`NATIVE_LIBRARY`].
pub fn check_beside(sources: SourceSet, directory: &Path) -> Result<CheckedModule, LoadError> {
    seismic_lang::source::check_beside(sources, directory, NativeAssets::All(NATIVE_LIBRARY))
}
