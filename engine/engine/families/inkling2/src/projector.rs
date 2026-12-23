//! The Inkling 2 vision projector (`inkling2v`): a 23-layer ViT with 2D axial
//! RoPE, bilinearly sampled 32×32 position embeddings, pre-LayerNorm,
//! LayerScale (`ls1`/`ls2`), and a 2-layer MLP spatial merger.

use perchcore_artifacts::gguf::Directory;
use perchcore_family_common::{ProjectorMetadata, Tensors, projector_type, rotary};
use perchcore_family_contracts::{
    ActivationDType, CellReduction, FamilyError, ImportTransform, MergerStage, PositionSampling,
    VisionActivation, VisionAttention, VisionAttentionScale, VisionAttentionSpan, VisionBlock,
    VisionRotary,
    VisionDescription, VisionFeedForward, VisionLinear, VisionMerger, VisionNorm, VisionOperator,
    VisionPositions, VisionPreprocessing, VisionResampling, VisionResize, VisionStem, VisionUp,
    WeightDescriptor, checked_product,
};

const PROJECTOR_TYPE: &str = "inkling2v";
const ROTARY_BASE: f64 = 10_000.0;

fn invalid(message: impl Into<String>) -> FamilyError {
    FamilyError::invalid(message)
}

fn product(dimensions: &[u64]) -> Result<u64, FamilyError> {
    checked_product(dimensions).map_err(|error| invalid(error.to_string()))
}

/// Binds an optional single-token class embedding or class position tensor,
/// accepting `[hidden]` or `[1, hidden]` consistently.
fn bind_optional_class_vector(
    tensors: &mut Tensors<'_>,
    name: &str,
    hidden: u64,
) -> Result<Option<WeightDescriptor>, FamilyError> {
    if !tensors.contains(name) {
        return Ok(None);
    }
    let shape = tensors.shape(name)?.to_vec();
    match shape.as_slice() {
        [cols] | [1, cols] if *cols == hidden => Ok(Some(tensors.bind(name, &[hidden])?)),
        _ => Err(invalid(format!(
            "inkling2v {name} has unexpected shape {shape:?}, expected [{hidden}] or [1, {hidden}]"
        ))),
    }
}

/// Interpret an Inkling 2 vision projector (`inkling2v`) for a decoder of
/// `target_width`.
pub fn describe_projector(
    directory: &Directory,
    target_width: u64,
) -> Result<Box<VisionDescription>, FamilyError> {
    projector_type(directory, &[(PROJECTOR_TYPE, ())], target_width)?;
    let meta = ProjectorMetadata::new(directory);
    meta.ignore("clip.has_vision_encoder");
    meta.ignore("clip.projector_type");
    meta.ignore("clip.vision.projector_type");
    let depth = meta.bounded_block_count("clip.vision.block_count")?;
    let hidden = meta.integer("clip.vision.embedding_length")?;
    let intermediate = meta.integer("clip.vision.feed_forward_length")?;
    let heads = meta.integer("clip.vision.attention.head_count")?;
    let patch = meta.integer("clip.vision.patch_size")?;
    let merge = meta.integer("clip.vision.spatial_merge_size")?;
    let output_hidden = meta.integer("clip.vision.projection_dim")?;
    let image_size = meta.integer("clip.vision.image_size")?;
    let epsilon = meta.positive_number("clip.vision.attention.layer_norm_epsilon")?;
    let rotary_base = meta
        .optional_positive_number("clip.vision.rope.freq_base")?
        .unwrap_or(ROTARY_BASE);
    if let Some(use_gelu) = meta.optional_bool("clip.use_gelu")? {
        if !use_gelu {
            return Err(invalid("inkling2v clip.use_gelu must be true"));
        }
    }
    if !hidden.is_multiple_of(heads) || !(hidden / heads).is_multiple_of(4) {
        return Err(invalid(
            "inkling2v projector heads do not split into 2-D rotary heads",
        ));
    }
    if !image_size.is_multiple_of(patch) {
        return Err(invalid(
            "inkling2v image_size is not a multiple of patch_size",
        ));
    }
    let width = hidden / heads;
    let side = image_size / patch;
    if let Some(grid_size) = meta.optional_integer("clip.vision.position_grid_size")? {
        if grid_size != side {
            return Err(invalid(format!(
                "inkling2v clip.vision.position_grid_size ({grid_size}) disagrees with image_size/patch_size ({side})"
            )));
        }
    }
    if let Some(scale_factor) = meta.optional_integer("clip.vision.projector.scale_factor")? {
        if scale_factor != merge {
            return Err(invalid(format!(
                "inkling2v clip.vision.projector.scale_factor ({scale_factor}) disagrees with spatial_merge_size ({merge})"
            )));
        }
    }
    let max_patches = product(&[side, side])?;

    let mut tensors = meta.tensors()?;
    let layer_norm = |tensors: &mut Tensors, stem: &str| -> Result<VisionNorm, FamilyError> {
        Ok(VisionNorm::Layer {
            weight: tensors.bind(&format!("{stem}.weight"), &[hidden])?,
            bias: tensors.bind(&format!("{stem}.bias"), &[hidden])?,
            epsilon,
        })
    };
    let biased = |tensors: &mut Tensors,
                  stem: &str,
                  outputs: u64,
                  inputs: u64,
                  transforms: Vec<ImportTransform>|
     -> Result<VisionLinear, FamilyError> {
        Ok(VisionLinear {
            weight: tensors.bind_transformed(
                &format!("{stem}.weight"),
                &[outputs, inputs],
                transforms.clone(),
            )?,
            bias: Some(tensors.bind_transformed(
                &format!("{stem}.bias"),
                &[outputs],
                transforms,
            )?),
            clamp: None,
        })
    };
    // Inkling 2's vision tower uses adjacent-pair 2-D axial RoPE (GGUF `mode=0`:
    // first half of each head rotates by column, second half by row); our vision
    // rotary kernel pairs column `i < W/2` with `i + W/2`, so deinterleave Q/K.
    let rotary = vec![rotary::half_split_rows(width, width)];

    let patch_frame = tensors.bind("v.patch_embd.weight", &[hidden, 3, patch, patch])?;
    let positions = VisionPositions {
        table: tensors.bind("v.position_embd.weight", &[max_patches, hidden])?,
        sampling: PositionSampling::PixelCenters { side },
    };
    let pre_norm = layer_norm(&mut tensors, "v.pre_ln")?;

    // Active CLS token & its position embedding (`cls = class_embd + class_position_embd`),
    // prepended at row 0 before `v.pre_ln`, attended by all ViT blocks at RoPE `(0, 0)`,
    // and sliced off before the spatial merger.
    let registers = bind_optional_class_vector(&mut tensors, "v.class_embd", hidden)?;
    let register_positions =
        bind_optional_class_vector(&mut tensors, "v.class_position_embd.weight", hidden)?;
    if register_positions.is_some() && registers.is_none() {
        return Err(invalid(
            "inkling2v v.class_position_embd.weight requires v.class_embd",
        ));
    }

    let stem = VisionStem::Patch {
        frames: vec![patch_frame],
        bias: None,
        positions: Some(positions),
        norm: Some(pre_norm),
        registers,
        register_positions,
    };

    let mut blocks = Vec::with_capacity(depth as usize);
    for index in 0..depth {
        let p = format!("v.blk.{index}.");
        let ls1: Option<WeightDescriptor> = if tensors.contains(&format!("{p}ls1.weight")) {
            Some(tensors.bind(&format!("{p}ls1.weight"), &[hidden])?)
        } else {
            None
        };
        let ls2: Option<WeightDescriptor> = if tensors.contains(&format!("{p}ls2.weight")) {
            Some(tensors.bind(&format!("{p}ls2.weight"), &[hidden])?)
        } else {
            None
        };
        blocks.push(VisionBlock {
            operator_norm: layer_norm(&mut tensors, &format!("{p}ln1"))?,
            operator: VisionOperator::Attention(VisionAttention {
                heads,
                kv_heads: heads,
                width,
                query: biased(&mut tensors, &format!("{p}attn_q"), hidden, hidden, rotary.clone())?,
                key: biased(&mut tensors, &format!("{p}attn_k"), hidden, hidden, rotary.clone())?,
                value: biased(&mut tensors, &format!("{p}attn_v"), hidden, hidden, Vec::new())?,
                query_norm: None,
                key_norm: None,
                value_norm: None,
                rotary: Some(VisionRotary::standard(rotary_base)),
                scale: VisionAttentionScale::InverseSqrtWidth,
                span: VisionAttentionSpan::Full,
                output: biased(&mut tensors, &format!("{p}attn_out"), hidden, hidden, Vec::new())?,
            }),
            operator_post_norm: None,
            feedforward_norm: layer_norm(&mut tensors, &format!("{p}ln2"))?,
            feedforward: VisionFeedForward {
                up: VisionUp::Plain(biased(
                    &mut tensors,
                    &format!("{p}ffn_up"),
                    intermediate,
                    hidden,
                    Vec::new(),
                )?),
                activation: VisionActivation::GeluErf,
                down: biased(&mut tensors, &format!("{p}ffn_down"), hidden, intermediate, Vec::new())?,
            },
            feedforward_post_norm: None,
            ls1,
            ls2,
        });
    }

    let merged_width = product(&[merge, merge, hidden])?;
    let stage1_out = tensors.rows("mm.1.weight")?;
    if let Some(proj_hidden) = meta.optional_integer("clip.vision.projector.hidden_size")? {
        if proj_hidden != stage1_out {
            return Err(invalid(format!(
                "inkling2v clip.vision.projector.hidden_size ({proj_hidden}) disagrees with mm.1.weight rows ({stage1_out})"
            )));
        }
    }
    let merger_bias = match meta.optional_bool("clip.vision.projector.use_bias")? {
        Some(flag) => flag,
        None => tensors.contains("mm.1.bias"),
    };
    let merger_linear = |tensors: &mut Tensors,
                         stem: &str,
                         outputs: u64,
                         inputs: u64|
     -> Result<VisionLinear, FamilyError> {
        Ok(VisionLinear {
            weight: tensors.bind(&format!("{stem}.weight"), &[outputs, inputs])?,
            bias: if merger_bias {
                Some(tensors.bind(&format!("{stem}.bias"), &[outputs])?)
            } else {
                None
            },
            clamp: None,
        })
    };
    let merger = VisionMerger {
        norm: None,
        reduction: CellReduction::Concatenate,
        padding: Default::default(),
        standardize: None,
        projection_norm: None,
        stages: vec![
            MergerStage {
                linear: merger_linear(&mut tensors, "mm.1", stage1_out, merged_width)?,
                norm: None,
                activation: Some(VisionActivation::GeluErf),
            },
            MergerStage {
                linear: merger_linear(&mut tensors, "mm.2", output_hidden, stage1_out)?,
                norm: None,
                activation: None,
            },
        ],
        feed_forward: None,
        output_norm: None,
        framing: None,
    };
    tensors.finish()?;

    let description = Box::new(VisionDescription {
        activation_dtype: ActivationDType::BF16,
        hidden,
        output_hidden,
        preprocessing: VisionPreprocessing {
            resize: VisionResize::PatchBudget { max_patches },
            resampling: VisionResampling::Bicubic,
            mean: meta.f64_array("clip.vision.image_mean")?,
            std: meta.f64_array("clip.vision.image_std")?,
            channels: 3,
            patch,
            merge,
        },
        stem,
        window: None,
        blocks,
        merger,
    });
    meta.finish()?;
    description
        .validate()
        .map_err(|error| invalid(error.to_string()))?;
    Ok(description)
}
