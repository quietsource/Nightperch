//! One-shot native weight import. The staged source and resident destination
//! are already allocated from the admitted plan before submit.

use super::{ImportProgram, ReadySubmission};
use crate::{
    DeviceError, ImportLaunchCore, ImportWorkspaceLease, ResidentWeightSlot, Stored, SubmitError,
    ValidatedImportLaunch, WeightStorageIdentity, native::AttestedImport,
};
use perchcore_kernels::{import_dense, packing_bound, repack_weight};
use seismic_io::Want;
use seismic::{NativeKernel, NativeTensorBatch, Tensor, memory::TransientBuffer};

pub struct NativeImportProgram {
    identity: WeightStorageIdentity,
    handle: AttestedImport,
}

impl NativeImportProgram {
    pub(crate) fn new(identity: WeightStorageIdentity, handle: AttestedImport) -> Self {
        Self { identity, handle }
    }

    /// Add a validated import to a device batch. The returned launch keeps
    /// its mapped or staged source and resident destination owned until the
    /// batch has completed.
    pub(crate) fn enqueue(
        &self,
        batch: &mut NativeTensorBatch,
        mut launch: ValidatedImportLaunch,
    ) -> Result<ValidatedImportLaunch, (SubmitError, ValidatedImportLaunch)> {
        let result = (|| -> Result<(), SubmitError> {
            let (core, workspace, destination) = launch.submission_parts_mut();
            if core.plan().storage_identity() != self.identity {
                return Err(SubmitError::Invariant(crate::InvariantError {
                    context: "native import program",
                    detail: "launch destination differs from the attested weight slot".into(),
                }));
            }
            fill_staged_source(core.source().stored(), core.plan(), workspace.upload_mut())?;
            let (resident, bound) = destination.parts_mut();
            enqueue_into(&self.handle, batch, workspace.source(), resident, bound)
        })();
        if let Err(error) = result {
            return Err((error, launch));
        }
        Ok(launch)
    }
}

impl ImportProgram for NativeImportProgram {
    type Submission = ReadySubmission<ImportLaunchCore, ImportWorkspaceLease, ResidentWeightSlot>;

    fn submit(
        &mut self,
        charges: &seismic::Charges,
        mut launch: ValidatedImportLaunch,
    ) -> Result<Self::Submission, (SubmitError, ValidatedImportLaunch)> {
        let result = (|| -> Result<(), SubmitError> {
            let (core, workspace, destination) = launch.submission_parts_mut();
            if core.plan().storage_identity() != self.identity {
                return Err(SubmitError::Invariant(crate::InvariantError {
                    context: "native import program",
                    detail: "launch destination differs from the attested weight slot".into(),
                }));
            }
            fill_staged_source(core.source().stored(), core.plan(), workspace.upload_mut())?;
            let (resident, bound) = destination.parts_mut();
            import_into(&self.handle, charges, workspace.source(), resident, bound)
        })();
        if let Err(error) = result {
            return Err((error, launch));
        }
        let (core, workspace, destination) = launch.into_submission_parts();
        Ok(ReadySubmission::new(core, workspace, destination))
    }
}

/// Stream `stored`'s range of its artifact, each chunk to `sink` with its
/// offset in the range as it lands: one stream on its volume's link, around
/// the file cache (`FileSource::stream`, a load's: no deadline).
fn stream_stored(
    stored: &Stored,
    sink: &mut dyn FnMut(u64, &[u8]) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let (source, offset, length) = stored.file_range();
    source.stream(offset, length, Want::undated(0.), sink)
}

/// Write a staged upload from its stored source, the one way every import
/// does: where the host addresses the upload in place (host memory, unified
/// memory), the stored range read straight into it; otherwise each chunk of
/// the range written into it as it lands ([`stream_stored`]); or, where the
/// host prepares the bytes, the range gathered whole and transformed.
pub(crate) fn fill_staged_source(
    stored: &Stored,
    plan: &crate::WeightPlan,
    upload: &mut Tensor,
) -> Result<(), SubmitError> {
    let transfer = |error: String| SubmitError::Device(DeviceError::Transfer(error));
    if !plan.slice.is_full() {
        let bytes = if plan.host_prepared() {
            let raw = stored_source_bytes(stored)?;
            let transformed =
                crate::import_transforms::upload_bytes(plan, stored, raw).map_err(transfer)?;
            slice_transformed_upload_bytes(plan, stored, &transformed).map_err(transfer)?
        } else {
            crate::mesh::slice_stored_upload_bytes(stored, &plan.slice).map_err(transfer)?
        };
        if upload.byte_len() != bytes.len() as u64 {
            return Err(transfer("sliced source byte length differs from its tensor".into()));
        }
        return upload.write_from_host(&bytes).map_err(|error| transfer(error.to_string()));
    }
    if plan.host_prepared() {
        let raw = stored_source_bytes(stored)?;
        if let Some(base) = upload.shared_address() {
            let length = usize::try_from(upload.byte_len())
                .map_err(|_| transfer("transformed source exceeds the host address range".into()))?;
            // SAFETY: the upload is this import's alone, bound to no device work
            // until it is filled (`ResourceAllocator::import_workspace`), and its
            // `length` bytes from its first byte are its own (its byte length).
            let dst = unsafe { std::slice::from_raw_parts_mut(base.as_ptr(), length) };
            crate::import_transforms::upload_bytes_into(plan, stored, raw, dst)
                .map_err(transfer)?;
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            return Ok(());
        }
        let bytes = crate::import_transforms::upload_bytes(plan, stored, raw).map_err(transfer)?;
        if upload.byte_len() != bytes.len() as u64 {
            return Err(transfer("transformed source byte length differs from its tensor".into()));
        }
        return upload.write_from_host(&bytes).map_err(|error| transfer(error.to_string()));
    }
    let (source, offset, length) = stored.file_range();
    if upload.byte_len() != length {
        return Err(transfer("staged source byte length differs from its tensor".into()));
    }
    // The file's pieces land in the upload itself: no chunk passes through
    // a host buffer between, so an import stages nothing on the heap (whose
    // freed chunks the allocator keeps resident) and copies nothing twice.
    if let Some(base) = upload.shared_address() {
        let length = usize::try_from(length).map_err(|_| transfer("staged source exceeds the host address range".into()))?;
        // SAFETY: the upload is this import's alone, bound to no device work
        // until it is filled (`ResourceAllocator::import_workspace`), and its
        // `length` bytes from its first byte are its own (its byte length).
        let bytes = unsafe { std::slice::from_raw_parts_mut(base.as_ptr(), length) };
        let result = source.read_into_for(offset, bytes, Want::undated(0.)).map_err(|error| transfer(error.to_string()));
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        return result;
    }
    upload.write_chunks(|write| stream_stored(stored, write)).map_err(|error| transfer(error.to_string()))
}

/// Apply `plan.slice` to already host-transformed upload bytes (e.g. a fused
/// tensor sliced via `ImportTransform::Rows` prior to rank sharding).
fn slice_transformed_upload_bytes(
    plan: &crate::WeightPlan,
    stored: &Stored,
    transformed: &[u8],
) -> Result<TransientBuffer, String> {
    let shape = &plan.descriptor.shape;
    if plan.upload != plan.source {
        return crate::mesh::slice_raw_bytes(
            transformed,
            shape,
            perchcore_artifacts::gguf::Encoding::F32,
            &plan.slice,
        );
    }
    match stored {
        Stored::Dense { tensor, .. } => {
            let encoding = match tensor.dtype {
                seismic::DType::F32 => perchcore_artifacts::gguf::Encoding::F32,
                seismic::DType::F16 => perchcore_artifacts::gguf::Encoding::F16,
                seismic::DType::BF16 => perchcore_artifacts::gguf::Encoding::BF16,
                other => return Err(format!("unsupported dense dtype {other:?} for axis slice")),
            };
            crate::mesh::slice_raw_bytes(transformed, shape, encoding, &plan.slice)
        }
        Stored::GgmlBlocks { encoding, grid, .. } => match grid {
            None => crate::mesh::slice_raw_bytes(transformed, shape, *encoding, &plan.slice),
            Some(stored_grid) => crate::mesh::slice_planar_upload_bytes(
                transformed,
                shape,
                *encoding,
                stored_grid.grid,
                &plan.slice,
            ),
        },
    }
}

/// The artifact bytes of one stored source tensor, backed by OS anonymous
/// pages for large (`>= 1 MiB`) tensors so dropping returns physical RAM
/// immediately rather than retaining multi-GB slabs in `malloc`.
pub(crate) fn stored_source_bytes(stored: &Stored) -> Result<TransientBuffer, SubmitError> {
    let transfer = |error: String| SubmitError::Device(DeviceError::Transfer(error));
    let (source, offset, length) = stored.file_range();
    let length = usize::try_from(length)
        .map_err(|_| transfer("stored tensor exceeds the host address range".into()))?;
    let mut bytes = TransientBuffer::zeroed(length)
        .map_err(|error| transfer(format!("stored tensor of {length} bytes: {error}")))?;
    source
        .read_into_for(offset, &mut bytes, Want::undated(0.))
        .map_err(|error| transfer(error.to_string()))?;
    Ok(bytes)
}

/// Run one import from an uploaded source tensor into its resident
/// destination, then make the weight's packing bound (`bound`, where its
/// plan has one) from the resident weight. The import entries see a weight
/// as its `[B, N, K]` view: `K` the packing (last) axis, `N` the row axis,
/// `B` every leading matrix. That view keeps the row geometry of every
/// resident layout (a `rows16` row, an `mma16` row tile) and the source's
/// packets.
pub(crate) fn import_into(
    handle: &AttestedImport,
    charges: &seismic::Charges,
    source: &Tensor,
    destination: &Tensor,
    bound: Option<&mut Tensor>,
) -> Result<(), SubmitError> {
    let view = import_view(destination.extents())?;
    let source = shaped(source, &view, "source")?;
    let mut resident = shaped(destination, &view, "resident")?;
    match handle {
        AttestedImport::Dense(handle) => handle
            .call_into(
                charges,
                import_dense::Args { source: &source },
                import_dense::OutputArgs {
                    value: &mut resident,
                },
            )
            .map(|_| ()),
        AttestedImport::Repack { repack, .. } => repack
            .call_into(
                charges,
                repack_weight::Args { source: &source },
                repack_weight::OutputArgs {
                    value: &mut resident,
                },
            )
            .map(|_| ()),
    }
    .map_err(SubmitError::from_call)?;
    match bound {
        Some(bound) => bound_entry(handle)?
            .call(charges, packing_bound::Args {
                weight: destination,
                bound,
            })
            .map(|_| ())
            .map_err(SubmitError::from_call),
        None => Ok(()),
    }
}

/// Queue one import and the weight's packing bound: `import_into`,
/// completed with the batch.
pub(crate) fn enqueue_into(
    handle: &AttestedImport,
    batch: &mut NativeTensorBatch,
    source: &Tensor,
    destination: &Tensor,
    bound: Option<&mut Tensor>,
) -> Result<(), SubmitError> {
    let view = import_view(destination.extents())?;
    let source = shaped(source, &view, "source")?;
    let mut resident = shaped(destination, &view, "resident")?;
    match handle {
        AttestedImport::Dense(handle) => batch.push(
            handle,
            import_dense::Args { source: &source },
            import_dense::OutputArgs {
                value: &mut resident,
            },
        ),
        AttestedImport::Repack { repack, .. } => batch.push(
            repack,
            repack_weight::Args { source: &source },
            repack_weight::OutputArgs {
                value: &mut resident,
            },
        ),
    }
    .map_err(SubmitError::from_call)?;
    match bound {
        Some(bound) => batch
            .push(
                bound_entry(handle)?,
                packing_bound::Args {
                    weight: destination,
                    bound,
                },
                packing_bound::OutputArgs,
            )
            .map_err(SubmitError::from_call),
        None => Ok(()),
    }
}

/// Queue one import per leading matrix of `source` into its record's plain
/// view (`record_at`), completed in one batch: for a backend whose import
/// entries write ordinary storage rather than a record table
/// (`!AttestedImport::writes_records`).
pub(crate) fn import_records(
    handle: &AttestedImport,
    charges: &seismic::Charges,
    source: &Tensor,
    extents: &[u64],
    record_at: &dyn Fn(u64) -> Result<Tensor, String>,
) -> Result<(), SubmitError> {
    let transfer = |detail: String| SubmitError::Device(DeviceError::Transfer(detail));
    let view = import_view(extents)?;
    let source = shaped(source, &view, "source")?;
    let mut batch = NativeTensorBatch::new(charges);
    for index in 0..view[0] {
        let matrix = source
            .slice_leading(index, index + 1)
            .map_err(|error| transfer(error.to_string()))?;
        let record = record_at(index).map_err(transfer)?;
        enqueue_into(handle, &mut batch, &matrix, &record, None)?;
    }
    batch.submit().and_then(|done| done.wait()).map_err(SubmitError::from_call)
}

/// Import a whole banked expert stack (`[E, N, K]`) in bounded upload chunks
/// (at most 16 MiB per temporary upload buffer, minimum 1 expert) so an elastic
/// bank that grew whole after `release_upload()` never spikes temporary device
/// memory by a full layer stack.
pub(crate) fn import_whole_bounded(
    handle: &AttestedImport,
    charges: &seismic::Charges,
    weight: &crate::WeightPlan,
    stored: &Stored,
    records: &Tensor,
    record_at: &dyn Fn(u64) -> Result<Tensor, String>,
) -> Result<(), crate::WeightImportError> {
    let [experts, _, _] = import_view(&weight.shape).map_err(crate::WeightImportError::Submit)?;
    import_expert_ranges_bounded(handle, charges, weight, stored, records, &[(0, experts)], record_at)
}

/// Import specific contiguous expert index ranges `[start .. end)` of a banked
/// expert stack (`[E, N, K]`) in bounded `<= 16 MiB` upload chunks directly
/// into each expert's home record (`records[start..end]` / `record_at(e)`).
pub(crate) fn import_expert_ranges_bounded(
    handle: &AttestedImport,
    charges: &seismic::Charges,
    weight: &crate::WeightPlan,
    stored: &Stored,
    records: &Tensor,
    ranges: &[(u64, u64)],
    record_at: &dyn Fn(u64) -> Result<Tensor, String>,
) -> Result<(), crate::WeightImportError> {
    use crate::WeightImportError;

    if ranges.is_empty() {
        return Ok(());
    }
    let import_full = || -> Result<(), WeightImportError> {
        let source = crate::resources::filled_import(weight, stored, charges)?;
        if handle.writes_records() {
            import_into(handle, charges, &source, records, None).map_err(WeightImportError::Submit)
        } else {
            import_records(handle, charges, &source, records.extents(), record_at)
                .map_err(WeightImportError::Submit)
        }
    };
    let [experts, n, k] = import_view(&weight.shape).map_err(WeightImportError::Submit)?;
    if experts == 0 || !weight.slice.is_full() {
        return import_full();
    }
    const CHUNK_TARGET_BYTES: u64 = 16 * 1024 * 1024;
    if weight.host_prepared() || weight.source.is_planar() || !stored.parts().is_empty() {
        let per_expert_transforms = weight.descriptor.transforms.iter().all(|t| {
            matches!(
                t,
                perchcore_family_contracts::ImportTransform::ScaleBlocks { .. }
                    | perchcore_family_contracts::ImportTransform::Rows(_)
                    | perchcore_family_contracts::ImportTransform::AppendRows { .. }
                    | perchcore_family_contracts::ImportTransform::PermuteRows { .. }
                    | perchcore_family_contracts::ImportTransform::Scale { .. }
                    | perchcore_family_contracts::ImportTransform::ScaleByTensor { .. }
            )
        });
        if !per_expert_transforms || stored.slice_experts(0, 1).is_none() {
            return import_full();
        }
        let total_stored_bytes = stored.source_bytes().saturating_add(
            stored
                .parts()
                .iter()
                .map(|p| p.nbytes.saturating_add(p.grid.as_ref().map_or(0, |g| g.nbytes)))
                .sum::<u64>(),
        );
        let expert_bytes = (total_stored_bytes / experts).max(1);
        let chunk_experts = (CHUNK_TARGET_BYTES / expert_bytes).clamp(1, experts);
        if ranges == [(0, experts)] && chunk_experts == experts {
            return import_full();
        }
        for &(range_start, range_end) in ranges {
            let mut start = range_start;
            while start < range_end {
                let count = (range_end - start).min(chunk_experts);
                let chunk_stored = stored.slice_experts(start, count).ok_or_else(|| {
                    WeightImportError::Invalid(format!(
                        "expert slice [{start}..{}) exceeds stored tensor",
                        start + count
                    ))
                })?;
                let mut chunk_weight = weight.clone();
                chunk_weight.shape[0] = count;
                chunk_weight.descriptor.shape[0] = count;
                let source = crate::resources::filled_import(&chunk_weight, &chunk_stored, charges)?;
                if handle.writes_records() {
                    let dest = records
                        .slice_leading(start, start + count)
                        .map_err(|error| WeightImportError::Device(error.to_string()))?;
                    import_into(handle, charges, &source, &dest, None)
                        .map_err(WeightImportError::Submit)?;
                } else {
                    import_records(handle, charges, &source, &[count, n, k], &|i| record_at(start + i))
                        .map_err(WeightImportError::Submit)?;
                }
                start += count;
            }
        }
        return Ok(());
    }
    let (file_source, offset, length) = stored.file_range();
    if length % experts != 0 {
        return import_full();
    }
    let expert_bytes = length / experts;
    let matrix_elems = n
        .checked_mul(k)
        .ok_or_else(|| WeightImportError::Invalid("expert matrix element count overflows".to_owned()))?;
    let chunk_experts = (CHUNK_TARGET_BYTES / expert_bytes.max(1)).clamp(1, experts);
    if ranges == [(0, experts)] && chunk_experts == experts {
        return import_full();
    }
    let fill_chunk = |upload: &mut Tensor, chunk_offset: u64, chunk_len: u64| -> Result<(), WeightImportError> {
        if upload.byte_len() != chunk_len {
            return Err(WeightImportError::Invalid(format!(
                "chunked expert upload byte length {} differs from stored chunk {}",
                upload.byte_len(),
                chunk_len,
            )));
        }
        if let Some(base) = upload.shared_address() {
            let len = usize::try_from(chunk_len)
                .map_err(|_| WeightImportError::Invalid("chunked expert upload exceeds host address range".to_owned()))?;
            // SAFETY: `upload` is owned exclusively here and not bound to any device work yet.
            let bytes = unsafe { std::slice::from_raw_parts_mut(base.as_ptr(), len) };
            let result = file_source
                .read_into_for(chunk_offset, bytes, Want::undated(0.))
                .map_err(WeightImportError::Artifact);
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            result
        } else {
            upload
                .write_chunks(|write| {
                    file_source.stream(chunk_offset, chunk_len, Want::undated(0.), write)
                })
                .map_err(|error| WeightImportError::Device(error.to_string()))
        }
    };
    let mut full_upload: Option<Tensor> = None;
    for &(range_start, range_end) in ranges {
        let mut start = range_start;
        while start < range_end {
            let count = (range_end - start).min(chunk_experts);
            let chunk_elems = count
                .checked_mul(matrix_elems)
                .ok_or_else(|| WeightImportError::Invalid("chunked expert element count overflows".to_owned()))?;
            let chunk_offset = offset + start * expert_bytes;
            let chunk_len = count * expert_bytes;
            let mut tail_upload;
            let upload = if count == chunk_experts {
                if full_upload.is_none() {
                    // SAFETY: filled immediately below before any kernel binds it.
                    let tensor = unsafe { Tensor::uninitialized(charges, weight.upload, &[chunk_elems]) }
                        .map_err(|error| WeightImportError::allocating(seismic::Contract::Upload, &error))?;
                    full_upload = Some(tensor);
                }
                full_upload.as_mut().expect("full_upload just initialized")
            } else {
                // Release the full-chunk buffer before allocating a smaller chunk
                // so peak temporary memory never exceeds one chunk.
                full_upload = None;
                // SAFETY: filled immediately below before any kernel binds it.
                tail_upload = unsafe { Tensor::uninitialized(charges, weight.upload, &[chunk_elems]) }
                    .map_err(|error| WeightImportError::allocating(seismic::Contract::Upload, &error))?;
                &mut tail_upload
            };
            fill_chunk(upload, chunk_offset, chunk_len)?;
            if handle.writes_records() {
                let dest = records
                    .slice_leading(start, start + count)
                    .map_err(|error| WeightImportError::Device(error.to_string()))?;
                import_into(handle, charges, upload, &dest, None)
                    .map_err(WeightImportError::Submit)?;
            } else {
                import_records(handle, charges, upload, &[count, n, k], &|i| {
                    record_at(start + i)
                })
                .map_err(WeightImportError::Submit)?;
            }
            start += count;
        }
    }
    Ok(())
}

/// The entry that makes the packing bound of a weight `handle` imports.
fn bound_entry(handle: &AttestedImport) -> Result<&NativeKernel<packing_bound::Entry>, SubmitError> {
    match handle {
        AttestedImport::Repack {
            bound: Some(bound), ..
        } => Ok(bound),
        _ => Err(invariant(
            "a weight with a packing bound is imported without its bound's entry".into(),
        )),
    }
}

fn invariant(detail: String) -> SubmitError {
    SubmitError::Invariant(crate::InvariantError {
        context: "native import program",
        detail,
    })
}

/// The `[B, N, K]` import view of a weight of `extents`.
pub(crate) fn import_view(extents: &[u64]) -> Result<[u64; 3], SubmitError> {
    let (&k, leading) = extents
        .split_last()
        .ok_or_else(|| invariant("a resident weight has rank zero".into()))?;
    let (&n, matrices) = leading.split_last().unwrap_or((&1, &[]));
    let b = crate::planning::elements(matrices)
        .ok_or_else(|| invariant("resident matrix count overflowed".into()))?;
    Ok([b, n, k])
}

fn shaped(tensor: &Tensor, view: &[u64; 3], role: &str) -> Result<Tensor, SubmitError> {
    tensor.reshape(view).map_err(|error| {
        invariant(format!(
            "the {role} tensor has no [B, N, K] import view: {error}"
        ))
    })
}
