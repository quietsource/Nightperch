//! Models that suit a phone, each pinned to one file by revision and SHA-256.
pub struct Model {
    pub name: &'static str,
    pub about: &'static str,
    pub repo: &'static str,
    pub revision: &'static str,
    /// (file, bytes, SHA-256)
    pub file: (&'static str, u64, &'static str),
    pub projector: Option<(&'static str, u64, &'static str)>,
}

pub const CATALOG: [Model; 6] = [
    Model {
        name: "Qwen 3.5 0.8B",
        about: "Fast on any phone. Sees pictures.",
        repo: "unsloth/Qwen3.5-0.8B-GGUF",
        revision: "6ab461498e2023f6e3c1baea90a8f0fe38ab64d0",
        file: ("Qwen3.5-0.8B-Q4_K_M.gguf", 532_517_120, "bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517"),
        projector: Some(("mmproj-F16.gguf", 204_987_232, "56e4c6cfe73b0c82e3e82bc518d7591997e61d81f723fc41a586f4fa69ea2453")),
    },
    Model {
        name: "Qwen 3.5 2B",
        about: "The balance for most phones. Sees pictures.",
        repo: "unsloth/Qwen3.5-2B-GGUF",
        revision: "f6d5376be1edb4d416d56da11e5397a961aca8ae",
        file: ("Qwen3.5-2B-Q4_K_M.gguf", 1_280_835_840, "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223"),
        projector: Some(("mmproj-F16.gguf", 668_227_264, "7035e9cb8d7c6a9681d07eef9a364783e86ea4cd73faab2eabb4f43a101830c7")),
    },
    Model {
        name: "Qwen 3.5 4B",
        about: "Smarter; wants 8 GB of memory or more. Sees pictures.",
        repo: "unsloth/Qwen3.5-4B-GGUF",
        revision: "e87f176479d0855a907a41277aca2f8ee7a09523",
        file: ("Qwen3.5-4B-Q4_K_M.gguf", 2_740_937_888, "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4"),
        projector: Some(("mmproj-F16.gguf", 672_423_616, "cd88edcf8d031894960bb0c9c5b9b7e1fea6ebee02b9f7ce925a00d12891f864")),
    },
    Model {
        name: "Gemma 4 E2B",
        about: "Google's phone model; wants 8 GB. Sees pictures.",
        repo: "unsloth/gemma-4-E2B-it-GGUF",
        revision: "0314792d7f1f7e229411f620751375812bb9faf2",
        file: ("gemma-4-E2B-it-Q4_K_M.gguf", 3_106_738_272, "740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8"),
        projector: Some(("mmproj-F16.gguf", 985_654_080, "140be8d7849741f88c50757d529b84373ee8e27052cc2236855b537f4a8215fa")),
    },
    Model {
        name: "SmolVLM 500M",
        about: "Tiny model for looking at pictures.",
        repo: "ggml-org/SmolVLM-500M-Instruct-GGUF",
        revision: "72e986006ef53e37cdd3f6d4241c90b0f01df376",
        file: ("SmolVLM-500M-Instruct-Q8_0.gguf", 436_806_912, "9d4612de6a42214499e301494a3ecc2be0abdd9de44e663bda63f1152fad1bf4"),
        projector: Some(("mmproj-SmolVLM-500M-Instruct-Q8_0.gguf", 108_783_360, "d1eb8b6b23979205fdf63703ed10f788131a3f812c7b1f72e0119d5d81295150")),
    },
    Model {
        name: "Qwen 2.5 0.5B",
        about: "Smallest. Words only; weak with tools.",
        repo: "bartowski/Qwen2.5-0.5B-Instruct-GGUF",
        revision: "41ba88dbac95fed2528c92514c131d73eb5a174b",
        file: ("Qwen2.5-0.5B-Instruct-Q4_K_M.gguf", 397_808_192, "6eb923e7d26e9cea28811e1a8e852009b21242fb157b26149d3b188f3a8c8653"),
        projector: None,
    },
];
