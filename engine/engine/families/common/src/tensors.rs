//! The strict tensor binder: every weight a definition names is bound by its
//! exact stored name and shape, and at the end every stored tensor must have
//! been bound.

use crate::{CompanionForm, HeaderError, Metadata, OperandRecipes};
use perchcore_artifacts::gguf::{Directory, Encoding, TensorDescriptor};
use perchcore_family_contracts::{
    checked_product, DefinitionError, ImportTransform, RowPart, ScaleCodes, ScaledActivations,
    WeightDescriptor,
};
use std::collections::{HashMap, HashSet};

/// Whether `name` is a companion scale (`<stem>.scale` or `<stem>.input_scale`)
/// of a weight `<stem>.weight` admitted by `admits_weight`.
pub fn is_companion_scale(name: &str, admits_weight: impl FnOnce(&str) -> bool) -> bool {
    name.strip_suffix(".scale")
        .or_else(|| name.strip_suffix(".input_scale"))
        .is_some_and(|stem| admits_weight(&format!("{stem}.weight")))
}

pub struct Tensors<'a> {
    directory: &'a Directory,
    by_name: HashMap<&'a str, &'a TensorDescriptor>,
    bound: HashSet<&'a str>,
    /// Companion scale tensors claimed implicitly by `companion_scale` / `scale_grid`.
    /// Prevents a family from silently double-binding an architectural `.scale` tensor
    /// after its `.weight` counterpart already consumed it as a quantization scale.
    companion_bound: HashSet<&'a str>,
    recipes: OperandRecipes,
    applied_recipes: HashSet<&'a str>,
}

impl<'a> Tensors<'a> {
    /// Opens a strict tensor binder over `metadata`'s directory, parsing and
    /// accounting for any `<arch>.operand_recipe.{version,tensors,recipes}`
    /// declarations from `metadata`.
    pub fn new(metadata: &Metadata<'a>) -> Result<Self, HeaderError> {
        let recipes = metadata.operand_recipes()?;
        let directory = metadata.directory();
        let mut by_name = HashMap::with_capacity(directory.tensors.len());
        for tensor in &directory.tensors {
            by_name.entry(tensor.name.as_str()).or_insert(tensor);
        }
        Ok(Self {
            directory,
            by_name,
            bound: HashSet::with_capacity(directory.tensors.len()),
            companion_bound: HashSet::new(),
            recipes,
            applied_recipes: HashSet::new(),
        })
    }

    fn lookup(&self, name: &str) -> Option<&'a TensorDescriptor> {
        self.by_name.get(name).copied()
    }

    fn stored(&self, name: &str) -> Result<&'a TensorDescriptor, HeaderError> {
        self.lookup(name)
            .ok_or_else(|| HeaderError::MissingWeight(name.to_owned()))
    }

    pub fn contains(&self, name: &str) -> bool {
        self.by_name.contains_key(name)
    }

    /// The stored shape of `name`, outermost first.
    pub fn shape(&self, name: &str) -> Result<&'a [u64], HeaderError> {
        Ok(&self.stored(name)?.shape)
    }

    /// The outermost extent of a stored matrix.
    pub fn rows(&self, name: &str) -> Result<u64, HeaderError> {
        match self.shape(name)? {
            [rows, _] => Ok(*rows),
            shape => Err(HeaderError::NotMatrix {
                name: name.to_owned(),
                shape: shape.to_vec(),
            }),
        }
    }

    /// Binds `name` as stored, automatically attaching its stored companion
    /// scale when its encoding carries one (`F8E4M3` block scale grid or
    /// `Nvfp4` per-tensor/per-matrix scale); its stored shape must be `shape`.
    pub fn bind(&mut self, name: &str, shape: &[u64]) -> Result<WeightDescriptor, HeaderError> {
        // A vector stored with a unit axis (`[1, n]` or `[n, 1]`, as some converters write a
        // parameter vector) holds the same elements in the same order as `[n]`.
        if let [length] = *shape {
            let stored = self.stored(name)?.shape.as_slice();
            if stored == [1, length] || stored == [length, 1] {
                return self.bind_transformed(name, stored, vec![ImportTransform::Flatten]);
            }
        }
        self.bind_transformed(name, shape, Vec::new())
    }

    /// Binds a depthwise 1-D convolution kernel of `channels` × `taps`,
    /// accepting 2-D `[channels, taps]`, 3-D `[channels, 1, taps]`, and 4-D
    /// `[1, channels, 1, taps]` layouts and normalizing higher ranks to
    /// `[channels, taps]` via [`ImportTransform::MergeLeadingAxes`].
    pub fn bind_conv1d(
        &mut self,
        name: &str,
        channels: u64,
        taps: u64,
    ) -> Result<WeightDescriptor, HeaderError> {
        match self.stored(name)?.shape.as_slice() {
            [c, 1, k] if *c == channels && *k == taps => self.bind_transformed(
                name,
                &[channels, 1, taps],
                vec![ImportTransform::MergeLeadingAxes],
            ),
            [1, c, 1, k] if *c == channels && *k == taps => self.bind_transformed(
                name,
                &[1, channels, 1, taps],
                vec![ImportTransform::MergeLeadingAxes],
            ),
            _ => self.bind_transformed(name, &[channels, taps], Vec::new()),
        }
    }

    /// The `(rows, cols)` of a matrix stored as `[rows, cols]` or batched with
    /// a leading singleton axis as `[1, rows, cols]`.
    pub fn matrix_or_batched_shape(&self, name: &str) -> Result<(u64, u64), HeaderError> {
        match self.shape(name)? {
            [rows, cols] | [1, rows, cols] => Ok((*rows, *cols)),
            shape => Err(HeaderError::NotMatrix {
                name: name.to_owned(),
                shape: shape.to_vec(),
            }),
        }
    }

    /// Binds a `[rows, cols]` matrix, also accepting a leading singleton axis
    /// `[1, rows, cols]` normalized via [`ImportTransform::MergeLeadingAxes`].
    pub fn bind_matrix_or_batched(
        &mut self,
        name: &str,
        rows: u64,
        cols: u64,
    ) -> Result<WeightDescriptor, HeaderError> {
        match self.stored(name)?.shape.as_slice() {
            [1, r, c] if *r == rows && *c == cols => self.bind_transformed(
                name,
                &[1, rows, cols],
                vec![ImportTransform::MergeLeadingAxes],
            ),
            _ => self.bind_transformed(name, &[rows, cols], Vec::new()),
        }
    }

    /// Accepts `name`, when stored, as a weight the model never reads: its
    /// stored shape must be `shape`, it counts as bound, and no descriptor
    /// names it, so it is never planned or imported.
    pub fn bind_unused(&mut self, name: &str, shape: &[u64]) -> Result<(), HeaderError> {
        if self.contains(name) {
            self.bind(name, shape)?;
        }
        Ok(())
    }

    /// Binds `name`, stored exactly as `stored`, automatically attaching its
    /// encoding-driven companion scale (if any) before applying `transforms`;
    /// the descriptor's shape is the one they produce.
    pub fn bind_transformed(
        &mut self,
        name: &str,
        stored: &[u64],
        transforms: Vec<ImportTransform>,
    ) -> Result<WeightDescriptor, HeaderError> {
        let tensor = self.stored(name)?;
        assert!(
            !self.companion_bound.contains(tensor.name.as_str()),
            "tensor {:?} was already bound as a companion quantization scale; bind architectural `.scale` tensors before their `.weight`",
            tensor.name
        );
        if tensor.shape != stored {
            return Err(HeaderError::WeightShape {
                name: name.to_owned(),
                expected: stored.to_vec(),
                received: tensor.shape.clone(),
            });
        }
        checked_product(stored)?;
        let matrices = match stored {
            [stack, _, _] => *stack,
            _ => 1,
        };
        let mut all_transforms = Vec::with_capacity(transforms.len() + 1);
        if let Some(scale) = self.companion_scale(name, matrices)? {
            all_transforms.push(scale);
        }
        all_transforms.extend(transforms);
        let mut descriptor = WeightDescriptor {
            name: name.to_owned(),
            shape: stored.to_vec(),
            transforms: all_transforms,
        };
        descriptor.shape = descriptor.transformed_shape(stored)?;
        self.bound.insert(tensor.name.as_str());
        Ok(descriptor)
    }

    /// Binds one weight stored in parts: `first`, then the rows of each of
    /// `appended` in order (`ImportTransform::AppendRows`), each `(name,
    /// stored shape)`. Every part is bound as [`Self::bind`] binds it
    /// and read after its scale as stored or, under `merge_leading_axes`,
    /// with its leading axes merged (`MergeLeadingAxes`), to a matrix or
    /// vector of `first`'s row width: under no scale, or under its own grid
    /// of block scales of `first`'s tile and codes.
    pub fn bind_rows(
        &mut self,
        first: (&str, &[u64]),
        appended: &[(&str, &[u64])],
        merge_leading_axes: bool,
    ) -> Result<WeightDescriptor, HeaderError> {
        let read: &[ImportTransform] = if merge_leading_axes { &[ImportTransform::MergeLeadingAxes] } else { &[] };
        let (name, shape) = first;
        let mut weight = self.bind(name, shape)?;
        let scale = weight.transforms.clone();
        weight.transforms.extend_from_slice(read);
        let width = weight.transformed_shape(shape)?.get(1..).unwrap_or_default().to_vec();
        let mut parts = Vec::with_capacity(appended.len());
        for &(part, stored) in appended {
            let mut bound = self.bind(part, stored)?;
            let grid = match (&scale[..], &bound.transforms[..]) {
                ([], []) => None,
                (
                    [ImportTransform::ScaleBlocks {
                        tile,
                        codes,
                        activations,
                        ..
                    }],
                    [ImportTransform::ScaleBlocks {
                        tensor,
                        tile: part_tile,
                        codes: part_codes,
                        activations: part_activations,
                    }],
                ) if tile == part_tile
                    && codes == part_codes
                    && activations == part_activations =>
                {
                    Some(tensor.clone())
                }
                _ => {
                    return Err(DefinitionError::new(format!(
                        "{part:?} is no rows of {name:?}: it is scaled otherwise"
                    ))
                    .into());
                }
            };
            bound.transforms.extend_from_slice(read);
            let rows = bound.transformed_shape(stored)?;
            if rows.get(1..) != Some(&width[..]) {
                let mut expected = vec![rows.first().copied().unwrap_or(0)];
                expected.extend_from_slice(&width);
                return Err(HeaderError::WeightShape {
                    name: part.to_owned(),
                    expected,
                    received: rows,
                });
            }
            parts.push(RowPart {
                tensor: part.to_owned(),
                // A part of no rows the definition refuses.
                rows: rows.first().copied().unwrap_or(0),
                grid,
            });
        }
        weight.transforms.push(ImportTransform::AppendRows { parts });
        weight.shape = weight.transformed_shape(shape)?;
        Ok(weight)
    }

    /// Binds the stored companion `<stem>.scale` of `<stem>.weight` as the
    /// weight's scale: of an F8_E4M3 matrix or stack, which takes one, its
    /// grid of block scales ([`Self::scale_grid`]); of any other weight,
    /// NVFP4's per-tensor or per-matrix second-level scale, one F32 value
    /// per matrix, as its `ScaleByTensor`. `None` when the file stores none
    /// for a weight that takes none.
    ///
    /// A scaled weight whose producer calibrated it for FP4 activations
    /// (W4A4) also stores `<stem>.input_scale`, its static activation scale:
    /// its products take NVFP4 operands. The operand recipe scales each row
    /// by its own power of two, so the stored value is checked and
    /// acknowledged, not applied.
    pub fn companion_scale(
        &mut self,
        weight: &str,
        matrices: u64,
    ) -> Result<Option<ImportTransform>, HeaderError> {
        let declared = self.recipes.get(weight);
        let (Some(stem), Some(name)) = (
            weight.strip_suffix(".weight"),
            ImportTransform::companion_scale(weight),
        ) else {
            if let Some(recipe) = declared {
                return Err(HeaderError::OperandRecipe {
                    tensor: weight.to_owned(),
                    detail: format!(
                        "recipe {:?} requires a companion-scaled `.weight` tensor",
                        recipe.v1_recipe().unwrap_or("rounded")
                    ),
                });
            }
            return Ok(None);
        };
        let stored = self.stored(weight)?;
        if let Some(grid) = ImportTransform::scale_grid(weight, stored.encoding) {
            let scale = self.lookup(&grid).ok_or(HeaderError::MissingWeight(grid))?;
            return self.scale_grid(stored, scale, declared).map(Some);
        }
        // A `<stem>.scale` already bound explicitly by the family is an
        // architectural parameter (such as Gemma 4's `ffn_gate_inp.scale` and
        // `ffn_down_exps.scale`), never a quantization companion scale.
        let Some(scale) = self
            .lookup(&name)
            .filter(|scale| !self.bound.contains(scale.name.as_str()))
        else {
            if let Some(recipe) = declared {
                return Err(HeaderError::OperandRecipe {
                    tensor: weight.to_owned(),
                    detail: format!(
                        "recipe {:?} requires companion scale tensor {name:?} (encoding {:?})",
                        recipe.v1_recipe().unwrap_or("rounded"),
                        stored.encoding
                    ),
                });
            }
            return Ok(None);
        };
        let input = (stored.encoding == Encoding::Nvfp4)
            .then(|| self.lookup(&format!("{stem}.input_scale")))
            .flatten();
        if declared.is_some() && input.is_some() {
            return Err(HeaderError::OperandRecipe {
                tensor: weight.to_owned(),
                detail: format!("conflicts with legacy companion tensor \"{stem}.input_scale\""),
            });
        }
        let activations = match (declared, input) {
            (
                Some(recipe @ (ScaledActivations::Nvfp4 | ScaledActivations::Nvfp4FourOverSixMae)),
                None,
            ) if stored.encoding == Encoding::Nvfp4 => recipe,
            (Some(other), None) => {
                return Err(HeaderError::OperandRecipe {
                    tensor: weight.to_owned(),
                    detail: format!(
                        "recipe {:?} is incompatible with {:?} weight",
                        other.v1_recipe().unwrap_or("rounded"),
                        stored.encoding
                    ),
                });
            }
            (None, Some(_)) => ScaledActivations::Nvfp4,
            (None, None) => ScaledActivations::Rounded,
            (Some(_), Some(_)) => unreachable!("conflict checked above"),
        };
        for companion in std::iter::once(scale).chain(input) {
            if companion.encoding != Encoding::F32 || companion.shape != [matrices] {
                return Err(HeaderError::CompanionScale {
                    name: companion.name.clone(),
                    expected: CompanionForm::PerMatrix { matrices },
                    encoding: companion.encoding,
                    shape: companion.shape.clone(),
                });
            }
            self.bound.insert(companion.name.as_str());
            self.companion_bound.insert(companion.name.as_str());
        }
        if declared.is_some() {
            self.applied_recipes.insert(stored.name.as_str());
        }
        Ok(Some(ImportTransform::ScaleByTensor {
            tensor: scale.name.clone(),
            activations,
        }))
    }

    /// Binds `scale` as the grid of block scales of the F8_E4M3 matrix, or
    /// stack of matrices, `weight` (`ImportTransform::ScaleBlocks`): `[rows
    /// / r, columns / c]` (after the stack's extent) for the tiles `[r, c]`
    /// it tiles each matrix by (`ImportTransform::grid_tile`), of the codes
    /// its stored type names (`ScaleCodes::of_stored`: I8 UE8M0 bytes, F32
    /// scales), so each grid of a file is read in its own codes. Any other
    /// scale is refused, naming it.
    fn scale_grid(
        &mut self,
        weight: &'a TensorDescriptor,
        scale: &'a TensorDescriptor,
        declared: Option<ScaledActivations>,
    ) -> Result<ImportTransform, HeaderError> {
        let (stack, rows, columns) = match weight.shape[..] {
            [rows, columns] => (None, rows, columns),
            [stack, rows, columns] => (Some(stack), rows, columns),
            _ => {
                return Err(HeaderError::NotMatrix {
                    name: weight.name.clone(),
                    shape: weight.shape.clone(),
                });
            }
        };
        let (Some(codes), Some(tile)) = (
            ScaleCodes::of_stored(scale.encoding),
            ImportTransform::grid_tile(&weight.shape, &scale.shape),
        ) else {
            return Err(HeaderError::CompanionScale {
                name: scale.name.clone(),
                expected: CompanionForm::Grid { stack, rows, columns },
                encoding: scale.encoding,
                shape: scale.shape.clone(),
            });
        };
        let activations = match declared {
            None => ScaledActivations::Rounded,
            Some(ScaledActivations::Mxfp8) if codes == ScaleCodes::Ue8m0 && tile[1] == 32 => {
                ScaledActivations::Mxfp8
            }
            Some(other) => {
                return Err(HeaderError::OperandRecipe {
                    tensor: weight.name.clone(),
                    detail: format!(
                        "recipe {:?} is incompatible with F8_E4M3 {codes:?} {tile:?} weight",
                        other.v1_recipe().unwrap_or("rounded")
                    ),
                });
            }
        };
        self.bound.insert(scale.name.as_str());
        self.companion_bound.insert(scale.name.as_str());
        if declared.is_some() {
            self.applied_recipes.insert(weight.name.as_str());
        }
        Ok(ImportTransform::ScaleBlocks {
            tensor: scale.name.clone(),
            tile,
            codes,
            activations,
        })
    }

    /// The stored tensors bound by no role, in directory order.
    pub fn unbound(&self) -> impl Iterator<Item = &'a str> + '_ {
        self.directory
            .tensors
            .iter()
            .map(|tensor| tensor.name.as_str())
            .filter(|name| !self.bound.contains(name))
    }

    /// Proves every stored tensor was bound and every declared operand recipe
    /// was applied to a recipe-bearing weight transform, naming any that was not.
    pub fn finish(self) -> Result<(), HeaderError> {
        for tensor in self.recipes.tensors() {
            if !self.applied_recipes.contains(tensor) {
                return Err(HeaderError::OperandRecipe {
                    tensor: tensor.to_owned(),
                    detail: "declared operand recipe was not applied to a weight transform"
                        .into(),
                });
            }
        }
        let unbound = self.unbound().map(str::to_owned).collect::<Vec<_>>();
        if unbound.is_empty() {
            Ok(())
        } else {
            Err(HeaderError::UnboundWeights(unbound))
        }
    }
}
