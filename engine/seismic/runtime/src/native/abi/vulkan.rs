//! The Vulkan dialect of the generated prefix (Vulkan backend spec §5.2):
//! `#version` and the floor's extensions, the device feature macros, the
//! device library, the argument block, the workgroup size and the typed
//! group-memory views, and the suffix that calls the launch's kernel.

/// Device features a Vulkan prefix exposes as `SEISMIC_HAS_*` macros (and
/// the extensions they need). They are part of the rendered source, so of
/// the formation and tuning identities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VulkanFeatures {
    /// Lanes of one hardware subgroup: 32, or 64 holding two logical
    /// subgroups (`SEISMIC_SUBGROUP_LANES`).
    pub(crate) subgroup_lanes: u32,
    /// fp16 arithmetic (`SEISMIC_HAS_FLOAT16`).
    pub(crate) float16: bool,
    /// Subgroup 16x16x16 cooperative matrix, f16->f32 and s8->s32.
    pub(crate) matrix: bool,
    /// The device has cooperative matrices, formed or not
    /// (`SEISMIC_HAS_MATRIX_HARDWARE`): only the machine line's probe reads it.
    pub(crate) matrix_hardware: bool,
    /// Accumulator arrays of more than 4 matrix fragments compile correctly.
    pub(crate) wide_accumulators: bool,
    /// Mixed-signedness packed 4x8 dot product is accelerated.
    pub(crate) mixed_dot: bool,
    pub(crate) f32_atomic_add: bool,
    pub(crate) shared_int64_atomics: bool,
    /// The module may rely on invocations rejoining after a lane-varying
    /// loop (`SEISMIC_HAS_MAXIMAL_RECONVERGENCE`): the seal pass declares
    /// `MaximallyReconvergesKHR` where it does, and the uniformity check
    /// accepts a subgroup operation after such a loop only then.
    pub(crate) maximal_reconvergence: bool,
    /// Universal GPU device properties propagated as `SEISMIC_DEVICE_*`.
    pub(crate) device: seismic_lang::device::UniversalGpuProperties,
}

impl VulkanFeatures {
    /// The features an opened device with `facts` and `device` properties exposes.
    pub(crate) fn of(
        facts: &seismic_vulkan::FormationTarget,
        device: seismic_lang::device::UniversalGpuProperties,
    ) -> Self {
        Self {
            subgroup_lanes: facts.subgroup_lanes,
            float16: facts.float16,
            matrix: facts.matrix,
            matrix_hardware: facts.matrix_hardware,
            wide_accumulators: facts.wide_accumulators,
            mixed_dot: facts.mixed_dot,
            f32_atomic_add: facts.f32_atomic_add,
            shared_int64_atomics: facts.shared_int64_atomics,
            maximal_reconvergence: facts.maximal_reconvergence,
            device,
        }
    }

    /// The features for offline / unopened rendering of `facts`, using
    /// conservative Vulkan floor universal properties aligned with
    /// `facts.subgroup_lanes`.
    pub(crate) fn of_target(facts: &seismic_vulkan::FormationTarget) -> Self {
        let mut device = seismic_lang::device::UniversalGpuProperties::floor(
            seismic_lang::registry::BackendName::Vulkan,
        );
        device.subgroup_width = u64::from(facts.subgroup_lanes);
        Self::of(facts, device)
    }
}

/// The typed views of a Vulkan launch's one group-memory region, in
/// specialization-constant order after the workgroup size (ids 3..): view
/// name suffix, GLSL element type and element bytes. Every view covers the
/// whole region, and all of them alias it.
///
/// There is intentionally no 8-bit (`uint8_t`) view: the Vulkan floor requires
/// `workgroupMemoryExplicitLayout` (base, 16-bit, scalar) without 8-bit access
/// (e.g. Qualcomm Adreno X2-90, Issue #653), so no generated or authored Vulkan
/// shader may emit `OpCapability WorkgroupMemoryExplicitLayout8BitAccessKHR`.
/// Byte-granularity shared reads (`conversion::GlslShared`) unpack from 32-bit
/// words instead.
const SHARED_VIEWS: [(&str, &str, u64); 7] = [
    ("F32", "float", 4),
    ("F16", "float16_t", 2),
    ("BF16", "uint16_t", 2),
    ("U16", "uint16_t", 2),
    ("U32", "uint", 4),
    ("I32", "int", 4),
    ("UVEC4", "uvec4", 16),
];

/// First specialization-constant id of the shared views; ids 0..2 are the
/// workgroup size.
const SHARED_VIEW_CONSTANT: usize = 3;

/// Lengths of the shared views of a region of `shared_bytes` (at least one
/// element each), in specialization-constant order.
pub(crate) fn shared_view_lengths(shared_bytes: u64) -> Vec<u64> {
    SHARED_VIEWS
        .iter()
        .map(|(_, _, bytes)| shared_bytes.div_ceil(*bytes).max(1))
        .collect()
}

/// Group memory a pipeline reserves for `shared_bytes`: its largest view.
pub(crate) fn shared_footprint(shared_bytes: u64) -> u64 {
    SHARED_VIEWS
        .iter()
        .zip(shared_view_lengths(shared_bytes))
        .map(|((_, _, bytes), length)| bytes * length)
        .max()
        .expect("there are shared views")
}

/// The Vulkan device library (`vulkan_prelude.glsl`): element references,
/// conversions, rounded arithmetic, subgroup shuffles and fixed-order
/// reductions, packed dot products.
const PRELUDE: &str = include_str!("../vulkan_prelude.glsl");

/// Extensions every Vulkan source enables: the device floor's.
const EXTENSIONS: [&str; 22] = [
    "GL_GOOGLE_cpp_style_line_directive",
    "GL_EXT_buffer_reference",
    "GL_EXT_buffer_reference2",
    "GL_EXT_scalar_block_layout",
    "GL_EXT_shader_explicit_arithmetic_types",
    "GL_EXT_shader_16bit_storage",
    "GL_EXT_shader_8bit_storage",
    "GL_EXT_shared_memory_block",
    "GL_EXT_control_flow_attributes",
    "GL_EXT_integer_dot_product",
    "GL_EXT_spirv_intrinsics",
    "GL_KHR_memory_scope_semantics",
    "GL_KHR_shader_subgroup_basic",
    "GL_KHR_shader_subgroup_vote",
    "GL_KHR_shader_subgroup_arithmetic",
    "GL_KHR_shader_subgroup_ballot",
    "GL_KHR_shader_subgroup_shuffle",
    "GL_KHR_shader_subgroup_shuffle_relative",
    "GL_KHR_shader_subgroup_clustered",
    "GL_KHR_shader_subgroup_quad",
    "GL_EXT_shader_subgroup_extended_types_int8",
    "GL_EXT_shader_atomic_int64",
];

/// `#version`, the extensions, the device feature macros, the prelude, and
/// the push constants (the argument block's address and the device's tables
/// buffer's) with the tables buffer's layout (`seismic_native_library::VULKAN_TABLES_LAYOUT`).
pub(super) fn header(features: VulkanFeatures) -> String {
    let mut header = String::from("#version 460\n");
    let gated = [
        (
            features.float16,
            "GL_EXT_shader_subgroup_extended_types_float16",
        ),
        (features.matrix || features.matrix_hardware, "GL_KHR_cooperative_matrix"),
        (features.f32_atomic_add, "GL_EXT_shader_atomic_float"),
    ];
    for extension in EXTENSIONS
        .iter()
        .chain(gated.iter().filter(|(on, _)| *on).map(|(_, name)| name))
    {
        header.push_str(&format!("#extension {extension} : require\n"));
    }
    // Every floor device enables `vulkanMemoryModel` and
    // `vulkanMemoryModelDeviceScope` (`seismic_vulkan::device`). Opting into
    // the Vulkan memory model here makes `OpMemoryModel ... Vulkan` active for
    // every shader so `coherent` accesses emit `NonPrivatePointer` +
    // `MakePointerAvailable`/`MakePointerVisible` and device-scope barriers
    // flush/invalidate per-Shader-Array GL1 caches (e.g. RDNA2) rather than
    // bypassing L0 alone.
    header.push_str("#pragma use_vulkan_memory_model\n");
    header.push_str(&format!(
        "#define SEISMIC_SUBGROUP_LANES {}\n",
        features.subgroup_lanes
    ));
    for (name, on) in [
        ("FLOAT16", features.float16),
        ("MATRIX", features.matrix),
        ("MATRIX_HARDWARE", features.matrix_hardware),
        ("WIDE_ACCUMULATORS", features.wide_accumulators),
        ("MIXED_DOT", features.mixed_dot),
        ("F32_ATOMIC_ADD", features.f32_atomic_add),
        ("SHARED_INT64_ATOMICS", features.shared_int64_atomics),
        ("MAXIMAL_RECONVERGENCE", features.maximal_reconvergence),
    ] {
        header.push_str(&format!("#define SEISMIC_HAS_{name} {}\n", u8::from(on)));
    }
    header.push_str(PRELUDE);
    // Fixed for every program, ahead of the generated code that reads the
    // tables buffer (`conversion::render_lookups`).
    header.push_str(
        "layout(push_constant, scalar) uniform seismic_push_t { uint64_t seismic_arguments; uint64_t seismic_tables; };\n",
    );
    header.push_str(seismic_native_library::VULKAN_TABLES_LAYOUT);
    header
}

/// The argument block (buffer addresses, the scalar-result address, then
/// the words: there is no words buffer), read-only flags and workgroup size
/// of a source binding `bound`, each absent one's address 0
/// (`super::addresses`). The addresses of the buffers the launch only
/// reads, and the words, are read through the input block; those of the
/// address tables of ports it may write through, which it only reads,
/// through the address-table block; the rest through the argument block. So
/// formation knows which memory nothing in the launch writes, and that what
/// an address table holds points into its port's own bytes
/// (`seismic_vulkan::formation::INPUT_BLOCK`, `ADDRESS_TABLE_BLOCK`).
pub(super) fn tail(bound: &[super::BoundBuffer]) -> String {
    use super::BufferAccess;
    use seismic_vulkan::formation::{ADDRESS_TABLE_BLOCK, ARGUMENT_BLOCK, INPUT_BLOCK};
    let buffers = bound.len();
    let mut tail = format!("#define SEISMIC_BUFFER_SCALAR_RESULTS {buffers}\n");
    for block in [ARGUMENT_BLOCK, INPUT_BLOCK, ADDRESS_TABLE_BLOCK] {
        tail.push_str(&format!(
            "layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer {block} {{ uint64_t w[]; }};\n"
        ));
    }
    tail.push_str(&super::addresses(
        bound,
        |index| {
            let block = match bound[index].access {
                BufferAccess::ReadOnly => INPUT_BLOCK,
                BufferAccess::AddressTable => ADDRESS_TABLE_BLOCK,
                BufferAccess::Written => ARGUMENT_BLOCK,
            };
            format!("({block}(seismic_arguments).w[{index}])")
        },
        |_| "0ul".to_owned(),
    ));
    tail.push_str(&format!(
        "#define SEISMIC_SCALAR_RESULTS ({ARGUMENT_BLOCK}(seismic_arguments).w[{buffers}])\n\
         #define seismic_words ({INPUT_BLOCK}(seismic_arguments + {}ul).w)\n",
        (buffers + 1) * 8
    ));
    tail.push_str("#define SEISMIC_READONLY_(index) SEISMIC_READONLY_##index\n#define SEISMIC_READONLY(index) SEISMIC_READONLY_(index)\n");
    for (index, buffer) in bound.iter().enumerate() {
        let read_only = buffer.access == BufferAccess::ReadOnly;
        tail.push_str(&format!("#define SEISMIC_READONLY_{index} {read_only}\n"));
    }
    tail.push_str("layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;\n");
    tail
}

/// The group-memory views (`SHARED_VIEWS`), declared before the
/// representations and conversions, whose code reads them (a conversion's
/// `_SHARED` functions).
pub(super) fn shared_views() -> String {
    let mut views = String::new();
    for (ordinal, (name, ty, bytes)) in SHARED_VIEWS.iter().enumerate() {
        let lower = name.to_ascii_lowercase();
        views.push_str(&format!(
            "layout(constant_id = {}) const uint SEISMIC_SHARED_{name} = {}u;\nshared seismic_shared_{lower}_t {{ {ty} seismic_shared_{lower}[SEISMIC_SHARED_{name}]; }};\n",
            SHARED_VIEW_CONSTANT + ordinal,
            SHARED_DEFAULT_BYTES / bytes
        ));
    }
    views
}

/// The group-memory region the compiler sees before specialization: the
/// largest any floor device has (64 KiB), so constant indices into the
/// views compile. Pipelines always specialize the lengths to the launch's
/// `shared_bytes`; drivers allocate only the specialized size.
const SHARED_DEFAULT_BYTES: u64 = 64 << 10;

/// Calls the launch's kernel, which formation names with `SEISMIC_KERNEL`.
pub(super) const SUFFIX: &str = "\nvoid main() {\n    SEISMIC_KERNEL();\n}\n";
