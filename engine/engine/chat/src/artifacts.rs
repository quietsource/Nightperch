//! Device-free adaptation of package-owned tokenizer and template payloads.
//! This layer never reparses the package's raw GGUF directory.
use super::{
    BpeConfig, Normalization, PieceEncoding, PieceKind, Split, SplitBehavior, TemplateBundle,
    TemplateVariant, TokenId, TokenizerError,
};
use perchcore_artifacts::{
    gguf::{Array, Element, Elements, Kind, Scalar, Strings, Value as GgufValue},
    TemplatePayload, TokenizerPayload, UnsupportedReason,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// The text array `key`, decoded from the container's payload.
fn text<'a>(payload: &'a TokenizerPayload, key: &str) -> Result<&'a Strings, String> {
    match payload.value(key) {
        Some(GgufValue::Array(values)) => {
            match values.elements().map_err(|error| error.to_string())? {
                Elements::String(values) => Ok(values),
                _ => Err(format!("{key} requires strings")),
            }
        }
        _ => Err(format!("missing string array {key}")),
    }
}

/// The elements of an array, decoded from the container's payload.
fn elements(value: &Array) -> Result<&Elements, TokenizerError> {
    value
        .elements()
        .map_err(|error| TokenizerError::Invalid(error.to_string()))
}

fn strings(payload: &TokenizerPayload, key: &str) -> Result<Vec<String>, String> {
    Ok(text(payload, key)?.iter().map(str::to_owned).collect())
}

/// GGUF special-token ID keys and the template special-token names they map to.
/// GGUF spells the separator key `seperator_token_id`.
const SPECIAL_TOKEN_KEYS: &[(&str, &str)] = &[
    ("tokenizer.ggml.bos_token_id", "bos_token"),
    ("tokenizer.ggml.eos_token_id", "eos_token"),
    ("tokenizer.ggml.unknown_token_id", "unk_token"),
    ("tokenizer.ggml.padding_token_id", "pad_token"),
    ("tokenizer.ggml.seperator_token_id", "sep_token"),
    ("tokenizer.ggml.cls_token_id", "cls_token"),
    ("tokenizer.ggml.mask_token_id", "mask_token"),
];

/// Adapt literal package template sources and tokenizer special-token metadata
/// into the generic rendering bundle.
pub fn gguf_templates(
    templates: &TemplatePayload,
    tokenizer: &TokenizerPayload,
) -> Result<TemplateBundle, String> {
    let mut variants = BTreeMap::new();
    for item in &templates.sources {
        variants.insert(
            item.name.clone(),
            TemplateVariant {
                name: item.name.clone(),
                source: item.source.clone(),
                provenance: item.provenance.clone(),
            },
        );
    }
    // Only the pieces the special-token IDs name are read, in one pass.
    let key = "tokenizer.ggml.tokens";
    let pieces = match tokenizer.value(key) {
        Some(GgufValue::Array(pieces)) if pieces.kind() == Kind::String => pieces,
        Some(GgufValue::Array(_)) => return Err(format!("{key} requires strings")),
        _ => return Err(format!("missing string array {key}")),
    };
    let mut requested = Vec::new();
    for &(key, name) in SPECIAL_TOKEN_KEYS {
        if let Some(value) = tokenizer.value(key) {
            let id = value
                .unsigned()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or("invalid special-token ID")?;
            requested.push((name, id));
        }
    }
    let ids: Vec<usize> = requested.iter().map(|&(_, id)| id).collect();
    let resolved = pieces
        .elements_at(&ids)
        .map_err(|error| error.to_string())?;
    let mut tokens = BTreeMap::new();
    for ((name, _), element) in requested.into_iter().zip(resolved) {
        let Element::String(piece) = element.ok_or("special-token ID outside vocabulary")? else {
            unreachable!("a text array's elements are text")
        };
        tokens.insert(name.into(), piece.to_owned());
    }
    TemplateBundle::new(variants.into_values().collect(), "default".into(), tokens)
}

/// Whether a container's tokenizer begins every sequence with its BOS.
#[derive(Clone, Copy)]
enum SequenceStart {
    /// `tokenizer.ggml.add_bos_token` decides; the profile's default applies
    /// when the key is absent.
    Declared { default: bool },
    /// The BOS is inserted whatever the container declares.
    Always,
}

/// How BPE merges are sourced from a GGUF tokenizer payload.
#[derive(Clone, Copy, PartialEq, Eq)]
enum MergeSource {
    /// Explicit merge pairs in `tokenizer.ggml.merges`.
    Explicit,
    /// `tokenizer.ggml.merges` when present, else SentencePiece score-ranked
    /// merges reconstructed from `tokenizer.ggml.scores`.
    ExplicitOrScores,
}

/// One tokenizer scheme as the container names it. Each reproduces the
/// normalizer, pre-tokenizer and BPE options of the scheme's reference
/// `tokenizer.json`; absent-key defaults follow llama.cpp (18443257a30c,
/// `llama-vocab.cpp`), the GGUF reference reader.
struct Profile {
    normalization: Normalization,
    splits: &'static [(&'static str, SplitBehavior)],
    encoding: PieceEncoding,
    ignore_merges: bool,
    sequence_start: SequenceStart,
    merges: MergeSource,
    /// Whether `tokenizer.ggml.add_space_prefix` defaults to `true` when
    /// absent (SentencePiece SPM). Because `Normalization::Metaspace` does not
    /// prepend a leading U+2581, whole headers of such profiles must declare
    /// `tokenizer.ggml.add_space_prefix = false`.
    default_space_prefix: bool,
}

/// Contraction, letter, number, punctuation and whitespace pieces with
/// numbers split into groups of one to three digits (Llama 3).
const LLAMA3: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

impl Profile {
    /// The profile the container's `tokenizer.ggml.model` and
    /// `tokenizer.ggml.pre` name. Profiles are container facts, never model
    /// family ownership.
    fn select(model: &str, pre: Option<&str>) -> Result<Self, UnsupportedReason> {
        use SplitBehavior::Isolated;
        let byte_level = |splits, ignore_merges, add_bos| Self {
            normalization: Normalization::None,
            splits,
            encoding: PieceEncoding::ByteLevel,
            ignore_merges,
            sequence_start: SequenceStart::Declared { default: add_bos },
            merges: MergeSource::Explicit,
            default_space_prefix: false,
        };
        Ok(match (model, pre) {
            // Qwen 3.5 and Qwen 4 share the same pre-tokenizer regex and NFC
            // normalization; Qwen 4 is tiktoken-encoded (`ignore_merges = true`).
            ("gpt2", Some("qwen35" | "qwen4")) => Self {
                normalization: Normalization::Nfc,
                ..byte_level(
                    &[(
                        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                        Isolated,
                    )],
                    pre == Some("qwen4"),
                    false,
                )
            },
            // llama.cpp's Llama 3 pre-tokenizer: its pieces, merges ignored for
            // a piece in the vocabulary, the BOS by default.
            ("gpt2", Some("lfm2" | "llama-bpe")) => byte_level(&[(LLAMA3, Isolated)], true, true),
            // GLM-4 and GLM-5 read Llama 3's pieces with merges ignored for a
            // piece in the vocabulary and no BOS by default (cd959bae,
            // `llama-vocab.cpp:414-417`, `:2609-2614`).
            ("gpt2", Some("glm4" | "glm5")) => byte_level(&[(LLAMA3, Isolated)], true, false),
            // Digit groups of one to three first, then Llama 3 pieces over
            // whole digit runs.
            ("gpt2", Some("minicpm5")) => byte_level(
                &[
                    (r"\p{N}{1,3}", Isolated),
                    (
                        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                        Isolated,
                    ),
                ],
                false,
                false,
            ),
            // DeepSeek V3's pieces (DeepSeek V4.1's `tokenizer.json`): digit
            // groups of one to three, then CJK ideograph and kana runs, then
            // letter runs that may follow one ASCII punctuation mark. llama.cpp
            // reads `joyai-llm` with the same three expressions, merges ranked
            // and no BOS by default (cd959bae, `llama-vocab.cpp:327-335`,
            // `:2724-2727`).
            ("gpt2", Some("joyai-llm")) => byte_level(
                &[
                    (r"\p{N}{1,3}", Isolated),
                    ("[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+", Isolated),
                    (
                        r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##,
                        Isolated,
                    ),
                ],
                false,
                false,
            ),
            // GPT-4o / Inkling 2 pieces: case-split letter runs with trailing contractions.
            ("gpt2", Some("llama4" | "inkling2" | "gpt-4o")) => byte_level(
                &[(
                    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                    Isolated,
                )],
                true,
                false,
            ),
            // Tekken pieces: case-split letter runs and single digits.
            // llama.cpp reads `pixtral` with its Llama 3 expression instead,
            // and `tekken` with this one.
            ("gpt2", Some("pixtral" | "tekken")) => byte_level(
                &[(
                    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                    Isolated,
                )],
                true,
                true,
            ),
            // Tekken v15 pieces: same as Tekken, except digit runs split into
            // right-aligned groups of up to three digits (`"1234567"` -> `"1"`, `"234"`, `"567"`).
            ("gpt2", Some("tekken-num3")) => byte_level(
                &[(
                    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                    Isolated,
                )],
                true,
                true,
            ),
            // SentencePiece-style BPE: spaces become U+2581 and merges run over
            // the whole normalized text. llama.cpp inserts the BOS even when
            // the container declares none.
            ("gemma4", None) => Self {
                normalization: Normalization::Metaspace,
                splits: &[],
                encoding: PieceEncoding::MetaspaceByteFallback,
                ignore_merges: false,
                sequence_start: SequenceStart::Always,
                merges: MergeSource::Explicit,
                default_space_prefix: false,
            },
            // Ergo SentencePiece-style BPE: spaces become U+2581, byte fallback,
            // merges run over the whole normalized text, and BOS follows
            // tokenizer.ggml.add_bos_token (false by default). Community
            // ergo.cpp GGUFs spell this as `("bpe", Some("ergo"))`.
            ("ergo", None) | ("bpe", Some("ergo")) => Self {
                normalization: Normalization::Metaspace,
                splits: &[],
                encoding: PieceEncoding::MetaspaceByteFallback,
                ignore_merges: false,
                sequence_start: SequenceStart::Declared { default: false },
                merges: MergeSource::Explicit,
                default_space_prefix: false,
            },
            // SentencePiece (`LLAMA_VOCAB_TYPE_SPM`) as written by llama.cpp
            // (including `ggml-org/Ergo-GGUF` and community Ergo GGUFs):
            // spaces become U+2581, byte fallback, merges come from
            // `tokenizer.ggml.merges` when present or are reconstructed from
            // `tokenizer.ggml.scores`, BOS defaults to true, and whole headers
            // must declare `tokenizer.ggml.add_space_prefix = false`.
            ("llama", None | Some("default")) => Self {
                normalization: Normalization::Metaspace,
                splits: &[],
                encoding: PieceEncoding::MetaspaceByteFallback,
                ignore_merges: false,
                sequence_start: SequenceStart::Declared { default: true },
                merges: MergeSource::ExplicitOrScores,
                default_space_prefix: true,
            },
            _ => {
                return Err(UnsupportedReason::Tokenizer {
                    model: model.into(),
                    pre: pre.map(Into::into),
                })
            }
        })
    }
}

/// Tokenizer metadata the adaptation interprets (in addition to
/// [`SPECIAL_TOKEN_KEYS`]). Any other key could change encoding semantics, so
/// it is rejected.
const INTERPRETED_KEYS: &[&str] = &[
    "tokenizer.ggml.model",
    "tokenizer.ggml.pre",
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.merges",
    // Piece scores rank SentencePiece merges; explicit BPE ranks by merges.
    "tokenizer.ggml.scores",
    "tokenizer.ggml.eos_token_ids",
    "tokenizer.ggml.eog_token_ids",
    "tokenizer.ggml.eot_token_id",
    "tokenizer.ggml.eom_token_id",
    "tokenizer.ggml.add_bos_token",
    "tokenizer.ggml.add_eos_token",
    // Separators join sequence pairs for ranking; generation encodes one
    // sequence.
    "tokenizer.ggml.add_sep_token",
    "tokenizer.ggml.add_space_prefix",
    // Decoding emits every piece's bytes as they are: it never cleans up the
    // spaces before punctuation.
    "tokenizer.ggml.clean_spaces",
    "tokenizer.ggml.suppress_tokens",
    // Whether text is NFC-normalized: it must agree with the profile's
    // normalization, which the profile alone decides.
    "tokenizer.ggml.normalizer.nfc",
];

fn is_interpreted_key(key: &str) -> bool {
    INTERPRETED_KEYS.contains(&key)
        || SPECIAL_TOKEN_KEYS.iter().any(|&(special, _)| special == key)
}

/// Pieces that end a turn by the GGUF convention (llama.cpp 18443257a30c,
/// `llama-vocab.cpp` end-of-generation detection), besides the declared EOS,
/// EOT and EOM identities.
const TURN_ENDS: &[&str] = &[
    "<|eot_id|>",
    "<|im_end|>",
    "<|end|>",
    "<|return|>",
    "<|call|>",
    "<|flush|>",
    "<|calls|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "</s>",
    "<|eom_id|>",
    "<EOT>",
    "_<EOT>",
    "[EOT]",
    "[EOS]",
    "<|end_of_text|>",
    "<end_of_utterance>",
    "<eos>",
    "<turn|>",
    "<|tool_response>",
    "<｜end▁of▁sentence｜>",
    "[e~[",
];

/// The end-of-generation set: the declared identities plus the vocabulary's
/// turn-ending pieces. `<|end|>` only separates messages when the vocabulary
/// has harmony's `<|return|>` and `<|call|>` (or `<|calls|>` and
/// `<|flush|>`), and `</s>` is ordinary text when `<|tool_response>` ends
/// generation.
fn end_of_generation(
    pieces: &[String],
    declared: impl IntoIterator<Item = TokenId>,
) -> BTreeSet<TokenId> {
    let find = |text: &str| pieces.iter().position(|piece| piece == text);
    let mut stops: BTreeSet<TokenId> = declared.into_iter().collect();
    stops.extend(
        pieces
            .iter()
            .enumerate()
            .filter(|(_, piece)| TURN_ENDS.contains(&piece.as_str()))
            .map(|(id, _)| TokenId(id as u32)),
    );
    let stopping = |text: &str| find(text).is_some_and(|id| stops.contains(&TokenId(id as u32)));
    let mut ordinary = Vec::new();
    if stopping("<|end|>")
        && ((stopping("<|return|>") && stopping("<|call|>"))
            || (stopping("<|calls|>") && stopping("<|flush|>")))
    {
        ordinary.push("<|end|>");
    }
    if stopping("<|tool_response>") {
        ordinary.push("</s>");
    }
    for text in ordinary {
        if let Some(id) = find(text) {
            stops.remove(&TokenId(id as u32));
        }
    }
    stops
}

fn flag(payload: &TokenizerPayload, key: &str) -> Result<Option<bool>, TokenizerError> {
    match payload.value(key) {
        None => Ok(None),
        Some(GgufValue::Scalar(Scalar::Bool(value))) => Ok(Some(*value)),
        Some(_) => Err(TokenizerError::Invalid(format!("{key} requires a boolean"))),
    }
}

/// The vocabulary size of a tokenizer this engine supports, from the
/// payload's header facts alone: its profile, flags, array lengths and EOS.
/// Building the tokenizer checks every piece and merge.
pub fn gguf_tokenizer_vocabulary(payload: &TokenizerPayload) -> Result<usize, TokenizerError> {
    tokenizer_header(payload).map(|(_, vocabulary)| vocabulary)
}

/// The supported profile a tokenizer payload names, and its vocabulary size.
/// Every unknown key, an unsupported profile and every flag the engine does
/// not implement are reported together.
fn tokenizer_header(payload: &TokenizerPayload) -> Result<(Profile, usize), TokenizerError> {
    let mut unsupported = payload
        .metadata
        .iter()
        .filter(|entry| !is_interpreted_key(entry.name.as_str()))
        .map(|entry| UnsupportedReason::UnrecognizedMetadata {
            key: entry.name.clone(),
        })
        .collect::<Vec<_>>();
    let text = |key: &str| match payload.value(key) {
        None => Ok(None),
        Some(value) => value
            .string()
            .map(Some)
            .ok_or_else(|| TokenizerError::Invalid(format!("{key} requires text"))),
    };
    let profile = Profile::select(
        text("tokenizer.ggml.model")?.ok_or("missing tokenizer.ggml.model")?,
        text("tokenizer.ggml.pre")?,
    );
    for key in [
        "tokenizer.ggml.add_eos_token",
        "tokenizer.ggml.add_space_prefix",
        "tokenizer.ggml.clean_spaces",
    ] {
        if flag(payload, key)? == Some(true) {
            unsupported.push(UnsupportedReason::UnrecognizedMetadata { key: key.into() });
        }
    }
    let declared_nfc = flag(payload, "tokenizer.ggml.normalizer.nfc")?;
    if let (Ok(profile), Some(nfc)) = (&profile, declared_nfc) {
        if nfc != (profile.normalization == Normalization::Nfc) {
            unsupported.push(UnsupportedReason::UnrecognizedMetadata {
                key: "tokenizer.ggml.normalizer.nfc".into(),
            });
        }
    }
    let profile = match profile {
        Ok(profile) if unsupported.is_empty() => profile,
        Ok(_) => return Err(TokenizerError::Unsupported(unsupported)),
        Err(reason) => {
            unsupported.push(reason);
            return Err(TokenizerError::Unsupported(unsupported));
        }
    };
    let length = |key: &str| match payload.value(key) {
        Some(GgufValue::Array(values)) => Ok(values.len()),
        _ => Err(TokenizerError::Invalid(format!("missing array {key}"))),
    };
    let vocabulary = length("tokenizer.ggml.tokens")?;
    if vocabulary == 0 {
        return Err("the GGUF vocabulary is empty".into());
    }
    // Check SPM's default-true `add_space_prefix` only once `tokens` is
    // present (a whole header), so a leading metadata prefix that stops before
    // `tokens` never refuses a file whose `add_space_prefix = false` follows
    // the vocabulary arrays.
    if profile.default_space_prefix
        && flag(payload, "tokenizer.ggml.add_space_prefix")? != Some(false)
    {
        return Err(TokenizerError::Unsupported(vec![
            UnsupportedReason::UnrecognizedMetadata {
                key: "tokenizer.ggml.add_space_prefix".into(),
            },
        ]));
    }
    if length("tokenizer.ggml.token_type")? != vocabulary {
        return Err("GGUF token kinds do not cover the vocabulary".into());
    }
    match profile.merges {
        MergeSource::Explicit => {
            length("tokenizer.ggml.merges")?;
        }
        MergeSource::ExplicitOrScores => {
            if payload.value("tokenizer.ggml.merges").is_some() {
                length("tokenizer.ggml.merges")?;
            } else if length("tokenizer.ggml.scores")? != vocabulary {
                return Err("GGUF token scores do not cover the vocabulary".into());
            }
        }
    }
    additional_eos(payload, "tokenizer.ggml.eos_token_ids", vocabulary)?;
    additional_eos(payload, "tokenizer.ggml.eog_token_ids", vocabulary)?;
    match payload
        .value("tokenizer.ggml.eos_token_id")
        .and_then(|value| value.unsigned())
    {
        Some(eos) if eos < vocabulary as u64 => Ok((profile, vocabulary)),
        Some(_) => Err("tokenizer.ggml.eos_token_id is not a vocabulary token".into()),
        None => Err("missing EOS identity".into()),
    }
}

/// Additional end-of-generation identities declared by the container under `key`.
fn additional_eos(
    payload: &TokenizerPayload,
    key: &str,
    vocabulary: usize,
) -> Result<Vec<TokenId>, TokenizerError> {
    match payload.value(key) {
        None => Ok(Vec::new()),
        Some(GgufValue::Array(values)) => elements(values)?
            .iter()
            .map(|value| {
                match value {
                    Element::Unsigned(n) => u32::try_from(n).ok(),
                    Element::Signed(n) => u32::try_from(n).ok(),
                    _ => None,
                }
                .filter(|&n| (n as usize) < vocabulary)
                .map(TokenId)
                .ok_or_else(|| TokenizerError::Invalid(format!("{key} requires vocabulary tokens")))
            })
            .collect(),
        Some(_) => Err(TokenizerError::Invalid(format!("{key} requires an array"))),
    }
}

/// Reconstruct SentencePiece BPE merge pairs from `(pieces, scores, kinds)`,
/// matching `ErgoTokenizer.convert_from_spm_model` and `llama.cpp`'s
/// `llm_tokenizer_spm_session` greedy score-ranked bigram merges.
fn reconstruct_spm_merges(
    pieces: &[String],
    scores: &[f64],
    kinds: &[PieceKind],
) -> Result<Vec<(String, String)>, TokenizerError> {
    if scores.len() != pieces.len() {
        return Err("GGUF token scores do not cover the vocabulary".into());
    }
    let is_mergeable = |kind: PieceKind| {
        matches!(
            kind,
            PieceKind::Normal | PieceKind::UserDefined | PieceKind::Unused
        )
    };
    let mut mergeable_ids: HashMap<&str, usize> = HashMap::with_capacity(pieces.len());
    for (id, (piece, &kind)) in pieces.iter().zip(kinds).enumerate() {
        if is_mergeable(kind) {
            mergeable_ids.entry(piece.as_str()).or_insert(id);
        }
    }
    let mut ranked: Vec<(f64, usize, usize, usize)> = Vec::new();
    for (id, ((piece, &score), &kind)) in pieces.iter().zip(scores).zip(kinds).enumerate() {
        if !score.is_finite() {
            return Err("GGUF token scores must be finite".into());
        }
        if !is_mergeable(kind) {
            continue;
        }
        // Normalize -0.0 and +0.0 to 0.0 so equal-zero scores break ties by token index.
        let neg_score = if score == 0.0 { 0.0 } else { -score };
        for (split, _) in piece.char_indices().skip(1) {
            let (left, right) = piece.split_at(split);
            if let (Some(&left_id), Some(&right_id)) =
                (mergeable_ids.get(left), mergeable_ids.get(right))
            {
                ranked.push((neg_score, id, left_id, right_id));
            }
        }
    }
    ranked.sort_unstable_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });
    Ok(ranked
        .into_iter()
        .map(|(_, _, left_id, right_id)| (pieces[left_id].clone(), pieces[right_id].clone()))
        .collect())
}

/// Select and adapt a supported BPE profile entirely from the package's
/// literal tokenizer payload.
pub fn gguf_byte_bpe(
    payload: &TokenizerPayload,
    artifact_identity: String,
) -> Result<BpeConfig, TokenizerError> {
    let (profile, _) = tokenizer_header(payload)?;
    let pieces = strings(payload, "tokenizer.ggml.tokens")?;
    let mut kinds = match payload.value("tokenizer.ggml.token_type") {
        Some(GgufValue::Array(values)) => elements(values)?
            .iter()
            .map(|v| {
                let kind = match v {
                    Element::Unsigned(n) => n,
                    Element::Signed(n) => u64::try_from(n).map_err(|_| "invalid piece kind")?,
                    _ => return Err("invalid piece kind"),
                };
                Ok(match kind {
                    1 => PieceKind::Normal,
                    2 => PieceKind::Unknown,
                    3 => PieceKind::Control,
                    4 => PieceKind::UserDefined,
                    5 => PieceKind::Unused,
                    6 => PieceKind::Byte,
                    _ => return Err("invalid piece kind"),
                })
            })
            .collect::<Result<Vec<_>, &str>>()?,
        _ => return Err("missing GGUF token kinds".into()),
    };
    // A merge names two pieces separated by the first space after its first
    // character, so the left piece may itself be a space. When `merges` is
    // absent on a SentencePiece profile, reconstruct merges from `scores`.
    let merges = if payload.value("tokenizer.ggml.merges").is_some()
        || profile.merges == MergeSource::Explicit
    {
        strings(payload, "tokenizer.ggml.merges")?
            .into_iter()
            .map(|entry| {
                let split = entry
                    .char_indices()
                    .skip(1)
                    .find(|(_, c)| *c == ' ')
                    .map(|(index, _)| index)
                    .ok_or("BPE merge must contain two pieces")?;
                Ok((entry[..split].into(), entry[split + 1..].into()))
            })
            .collect::<Result<Vec<_>, TokenizerError>>()?
    } else {
        let scores = match payload.value("tokenizer.ggml.scores") {
            Some(GgufValue::Array(values)) => match elements(values)? {
                Elements::Float(scores) => scores.as_slice(),
                _ => return Err("tokenizer.ggml.scores requires floats".into()),
            },
            _ => return Err("missing GGUF token scores".into()),
        };
        if scores.len() != kinds.len() {
            return Err("GGUF token scores do not cover the vocabulary".into());
        }
        // SentencePiece BPE assigns learned merges negative scores (-0.0, -1.0, ...)
        // and user-defined pieces default score +0.0. llama.cpp's SentencePiece
        // converter maps user-defined pieces to Normal while preserving their +0.0
        // score; restore them to UserDefined so multi-byte user-defined pieces
        // (e.g., tab runs and HTML tags in Ergo) match tokenizer.json identically.
        if !kinds.contains(&PieceKind::UserDefined) {
            for (kind, &score) in kinds.iter_mut().zip(scores) {
                if *kind == PieceKind::Normal && score == 0.0 && score.is_sign_positive() {
                    *kind = PieceKind::UserDefined;
                }
            }
        }
        reconstruct_spm_merges(&pieces, scores, &kinds)?
    };
    let token = |key: &str| match payload.value(key) {
        None => Ok(None),
        Some(value) => value
            .unsigned()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| (n as usize) < pieces.len())
            .map(|n| Some(TokenId(n)))
            .ok_or_else(|| TokenizerError::Invalid(format!("{key} is not a vocabulary token"))),
    };
    let eos = token("tokenizer.ggml.eos_token_id")?.ok_or("missing EOS identity")?;
    let stop_tokens = end_of_generation(
        &pieces,
        [
            Some(eos),
            token("tokenizer.ggml.eot_token_id")?,
            token("tokenizer.ggml.eom_token_id")?,
        ]
        .into_iter()
        .flatten()
        .chain(additional_eos(payload, "tokenizer.ggml.eos_token_ids", pieces.len())?)
        .chain(additional_eos(payload, "tokenizer.ggml.eog_token_ids", pieces.len())?),
    );
    let add_bos = match profile.sequence_start {
        SequenceStart::Declared { default } => {
            flag(payload, "tokenizer.ggml.add_bos_token")?.unwrap_or(default)
        }
        SequenceStart::Always => true,
    };
    let implicit_bos = if add_bos {
        Some(token("tokenizer.ggml.bos_token_id")?.ok_or("implicit BOS requires a BOS identity")?)
    } else {
        None
    };
    let suppressed_tokens = match payload.value("tokenizer.ggml.suppress_tokens") {
        None => BTreeSet::new(),
        Some(GgufValue::Array(values)) => elements(values)?
            .iter()
            .map(|value| {
                match value {
                    Element::Signed(n) => u32::try_from(n).ok(),
                    Element::Unsigned(n) => u32::try_from(n).ok(),
                    _ => None,
                }
                .filter(|&n| (n as usize) < pieces.len())
                .map(TokenId)
                .ok_or("tokenizer.ggml.suppress_tokens requires vocabulary tokens")
            })
            .collect::<Result<_, _>>()?,
        Some(_) => return Err("tokenizer.ggml.suppress_tokens requires an array".into()),
    };
    Ok(BpeConfig {
        artifact_identity,
        pieces,
        kinds,
        merges,
        normalization: profile.normalization,
        splits: profile
            .splits
            .iter()
            .map(|&(pattern, behavior)| Split {
                pattern: pattern.into(),
                behavior,
            })
            .collect(),
        encoding: profile.encoding,
        ignore_merges: profile.ignore_merges,
        implicit_bos,
        stop_tokens,
        suppressed_tokens,
    })
}
