//! Softmax attention over history spans (`Operator::Attention`): the forms
//! the attention entries implement, their static axes, weight roles and
//! program binding.

pub(crate) mod graph;
pub(crate) mod pooled;
pub(crate) mod selection;
pub(crate) mod split;

use super::{PlanError, WeightPush, tail};
use crate::planning::{AttentionForm, AttentionWidths, GateSpec, KeyValueSpec, SeparateGate, ValueSpec};
use crate::{
    AbsorbedQueryBinding, AbsorbedQueryShape, AttentionBinding, AttentionShape,
    CandidatePool, CandidatesBinding,
    GroupedOutputBinding, GroupedOutputShape, IndexerBinding, LowRankQueryBinding, PickedBinding,
    PooledBinding, ScalableWeight, SelectionBinding, SelectionKeysBinding, SelectionShape,
};
use perchcore_family_contracts::{
    Attention, AttentionGate, AttentionSinks, Candidates, Decoder, GateFunction, GateGranularity,
    HeadNorm, HeadWeights, HistoryReads, HistoryRows, Indexer, IndexerInput, IndexerKeys,
    MediaRowAttention, Operator, OutputForm, OutputProjection, OutputRotary, Pool, PoolNorm,
    PooledRows, ProjectedRows, QueryKeys, QueryProjection, RmsNorm, Rotary, RotaryPair,
    RotaryPairing, RotaryPlacement, RowProducer, RowRounding, Selection, SublayerIndex,
    TokenDomain, ValueNorm, ValueSource, WeightKind,
};
use perchcore_state::{CodecSpec, HistoryEncoding, KvCodec};
use seismic::{DType, Element};

/// The rows of an attention's first source, the one its fresh rows join:
/// its own projected rows, or those of the earlier layer it shares.
#[derive(Clone, Copy, Debug)]
pub(crate) enum FreshRows<'a> {
    Own(&'a ProjectedRows),
    Shared(SublayerIndex),
}

/// [`FreshRows`] of `attention`. `Decoder::validate` keeps a pooled source
/// out of the first place.
pub(crate) fn fresh_rows(attention: &Attention) -> FreshRows<'_> {
    match &attention.fresh().rows {
        HistoryRows::Own(RowProducer::Projected(rows)) => FreshRows::Own(rows),
        HistoryRows::Shared { source, .. } => FreshRows::Shared(*source),
        HistoryRows::Own(RowProducer::Pooled(_)) => {
            panic!("a validated attention's first source is projected")
        }
    }
}

/// The norm of a pooled source's rows the entries run: an RMS norm of the
/// pooled row; a per-token norm of a pooled source's rows (no family's)
/// refused by name.
pub(crate) fn pooled_norm(rows: &PooledRows) -> Result<&RmsNorm, PlanError> {
    match &rows.norm {
        PoolNorm::Pooled(norm) => Ok(norm),
        PoolNorm::Token { .. } => Err(PlanError::Unsupported(
            "a pooled source's rows normed per token",
        )),
    }
}

/// [`pooled_norm`] of pooled rows of an admitted attention, which
/// [`admit`] holds to that form.
pub(crate) fn admitted_pooled_norm(rows: &PooledRows) -> &RmsNorm {
    pooled_norm(rows).expect("admission refuses every other pooled norm")
}

/// The rows of `attention`'s pooled sources (an indexer's pooled keys,
/// which `selected_read` admits, are not among them).
fn pooled_sources(attention: &Attention) -> impl Iterator<Item = &PooledRows> {
    attention.history.iter().filter_map(|source| match &source.rows {
        HistoryRows::Own(RowProducer::Pooled(rows)) => Some(rows),
        HistoryRows::Own(RowProducer::Projected(_)) | HistoryRows::Shared { .. } => None,
    })
}

/// A selected read over the layer's token rows (its first source's
/// `HistoryReads::Selected`): its indexer, scoring units of `keys.rate`
/// rows, and those pooled keys, which `pool_rows` makes into the keys'
/// Window and Block (`graph::select`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct SelectedRead<'a> {
    pub indexer: &'a Indexer,
    pub keys: &'a PooledRows,
}

/// The selected read of `reads` over token rows: none for a read of every
/// visible row, and every form the entries don't implement refused by
/// name.
pub(crate) fn selected_read(reads: &HistoryReads) -> Result<Option<SelectedRead<'_>>, PlanError> {
    let indexer = match reads {
        HistoryReads::Visible => return Ok(None),
        HistoryReads::Selected(Selection::Reuse { .. }) => {
            return Err(PlanError::Unsupported("a reused selection over token rows"));
        }
        HistoryReads::Selected(Selection::Own(indexer)) => indexer,
    };
    let IndexerKeys::Pooled(keys) = &indexer.keys else {
        return Err(PlanError::Unsupported(
            "indexer keys over token rows other than pooled keys",
        ));
    };
    if !matches!(keys.rounding, RowRounding::None) {
        return Err(PlanError::Unsupported("rounded pooled indexer keys"));
    }
    if !matches!(indexer.candidates, Candidates::All) {
        return Err(PlanError::Unsupported("a candidate pool over token rows"));
    }
    Ok(Some(SelectedRead { indexer, keys }))
}

/// [`selected_read`] of an admitted attention's first source, whose
/// selection [`admit`] holds to that form.
pub(crate) fn admitted_selection(attention: &Attention) -> Option<SelectedRead<'_>> {
    selected_read(&attention.fresh().reads)
        .expect("admission refuses every other selected read")
}

/// A layer's second source, read as an index list into its rows
/// (`attention_decode`/`_prefill`'s `selected_rows` over `selected`, `KS`
/// picks per row) in the softmax over its first.
#[derive(Clone, Copy, Debug)]
pub(crate) enum PickedSource<'a> {
    /// Its own pooled rows, picked by its own indexer (a Full layer):
    /// `pool_rows` makes them (at rate 1, each token's own row, which
    /// `attention_append_dense` stores), the indexer's entries key and pick
    /// them.
    Own {
        part: u32,
        rows: &'a PooledRows,
        indexer: &'a Indexer,
    },
    /// Part `part` of the earlier layer `source`'s pooled rows, picked by
    /// its own indexer over that layer's index keys (a Reindex layer): it
    /// makes no rows or keys, and its picks replace that layer's for the
    /// later layers reusing them.
    Reindex {
        source: SublayerIndex,
        part: u32,
        indexer: &'a Indexer,
    },
    /// Part `part` of the earlier layer `source`'s pooled rows, through the
    /// picks of the indexer of part `picker_part` of layer `picker` (a Reuse
    /// layer): it makes and picks nothing.
    Reused {
        source: SublayerIndex,
        part: u32,
        picker: SublayerIndex,
        picker_part: u64,
    },
}

impl PickedSource<'_> {
    /// The pooled source whose planes the second source of block `block`'s
    /// attention reads: part `part` of its own rows, or of its source
    /// layer's. A graph shared by blocks of one shape names no block; each
    /// block keeps its own (`PreparedTargetGraphs::pooled_source`).
    pub(crate) fn pooled(&self, block: u32) -> pooled::PooledSource {
        match *self {
            Self::Own { part, .. } => pooled::PooledSource { block, part },
            Self::Reindex { source, part, .. } | Self::Reused { source, part, .. } => {
                pooled::PooledSource { block: source.block, part }
            }
        }
    }
}

/// An attention sublayer at `index` of `decoder`: what its second source
/// resolves of the decoder's other layers (the indexer it reuses, the
/// pooled rows it reads, the candidate pool it produces or restricts to).
#[derive(Clone, Copy, Debug)]
pub(crate) struct DecoderSite<'a> {
    pub decoder: &'a Decoder,
    pub index: SublayerIndex,
}

/// The second source of `attention`, if it has one, in a form the entries
/// implement: its own pooled rows under an indexer over the low-rank query
/// row with latent keys, another layer's pooled rows under its own such
/// indexer over that layer's keys, or another layer's pooled rows through
/// an earlier layer's picks. Every other form is refused by name.
pub(crate) fn picked_source(attention: &Attention) -> Result<Option<PickedSource<'_>>, PlanError> {
    let second = match attention.history.as_slice() {
        [_] => return Ok(None),
        [_, second] => second,
        _ => {
            return Err(PlanError::Unsupported(
                "attention over more than two history sources",
            ));
        }
    };
    let pooled_part =
        |part: u64| u32::try_from(part).map_err(|_| PlanError::Unsupported("a pooled part past u32"));
    // The entries' indexer: its query over the low-rank query row.
    let admitted = |indexer: &Indexer| match indexer.query.input {
        IndexerInput::QueryRank => Ok(()),
        IndexerInput::Hidden => Err(PlanError::Unsupported(
            "an indexer over the hidden row of a pooled source",
        )),
    };
    match (&second.rows, &second.reads) {
        (_, HistoryReads::Visible) => Err(PlanError::Unsupported(
            "a pooled history source read whole",
        )),
        (
            HistoryRows::Own(RowProducer::Pooled(rows)),
            HistoryReads::Selected(Selection::Own(indexer)),
        ) => {
            admitted(indexer.as_ref())?;
            match (&indexer.keys, &indexer.candidates) {
                (IndexerKeys::Latent { .. }, Candidates::All | Candidates::Produce { .. }) => {}
                (IndexerKeys::Pooled(_), _) => {
                    return Err(PlanError::Unsupported(
                        "pooled indexer keys over a pooled source",
                    ));
                }
                // An indexer owning its rows has no earlier one over them.
                (IndexerKeys::Shared { .. }, _) | (_, Candidates::Restrict { .. }) => {
                    return Err(PlanError::Topology(
                        "a validated indexer over its own rows keeps their keys and restricts to no pool",
                    ));
                }
            }
            Ok(Some(PickedSource::Own {
                part: 1,
                rows,
                indexer,
            }))
        }
        (
            HistoryRows::Shared { source, part: rows_part },
            HistoryReads::Selected(Selection::Own(indexer)),
        ) => {
            admitted(indexer.as_ref())?;
            // Contract validation holds shared keys and a restriction to
            // the indexer keeping its own over the same rows: the rows'
            // owner, which a Shared source names.
            let owner = (*source, *rows_part);
            match (&indexer.keys, &indexer.candidates) {
                (IndexerKeys::Shared { source, part }, Candidates::All)
                    if (*source, *part) == owner => {}
                (
                    IndexerKeys::Shared { source, part },
                    Candidates::Restrict { source: producer, part: producer_part },
                ) if (*source, *part) == owner && (*producer, *producer_part) == owner => {}
                (IndexerKeys::Shared { .. }, _) => {
                    return Err(PlanError::Topology(
                        "a validated Reindex indexer shares the keys and pool of the rows' owner",
                    ));
                }
                (IndexerKeys::Pooled(_) | IndexerKeys::Latent { .. }, _) => {
                    return Err(PlanError::Unsupported(
                        "an indexer keeping its own keys over another layer's pooled rows",
                    ));
                }
            }
            Ok(Some(PickedSource::Reindex {
                source: *source,
                part: pooled_part(*rows_part)?,
                indexer,
            }))
        }
        (
            HistoryRows::Shared { source, part: rows_part },
            HistoryReads::Selected(Selection::Reuse { source: picker, part: picker_part }),
        ) => {
            // Contract validation holds the reused picks to the same rows.
            Ok(Some(PickedSource::Reused {
                source: *source,
                part: pooled_part(*rows_part)?,
                picker: *picker,
                picker_part: *picker_part,
            }))
        }
        (HistoryRows::Own(_), HistoryReads::Selected(Selection::Reuse { .. }))
        | (HistoryRows::Own(RowProducer::Projected(_)), _) => Err(PlanError::Topology(
            "a validated second source is pooled and reads its own picks or reuses another's",
        )),
    }
}

/// The own indexer of part `part` of the attention sublayer `index` of
/// `decoder`.
fn indexer_at(decoder: &Decoder, index: SublayerIndex, part: u64) -> Option<&Indexer> {
    match &decoder.attention(index)?.history.get(part as usize)?.reads {
        HistoryReads::Selected(Selection::Own(indexer)) => Some(indexer.as_ref()),
        _ => None,
    }
}

/// The picks a row reads from `attention`'s second source (`KS`): its own
/// indexer's `top`, or for a reused selection the top of the indexer it
/// reuses, which only its decoder (`site`) knows.
pub(crate) fn picks(attention: &Attention, site: Option<DecoderSite<'_>>) -> Result<u64, PlanError> {
    match picked_source(attention)? {
        None => Ok(0),
        Some(PickedSource::Own { indexer, .. } | PickedSource::Reindex { indexer, .. }) => {
            Ok(indexer.top)
        }
        Some(PickedSource::Reused { picker, picker_part, .. }) => {
            let site = site.ok_or(PlanError::Topology(
                "a reused selection's picks without its decoder",
            ))?;
            indexer_at(site.decoder, picker, picker_part)
                .map(|indexer| indexer.top)
                .ok_or(PlanError::Topology("a reused selection names no earlier indexer"))
        }
    }
}

/// The pooled rows a Reindex source reads: part `part` of the earlier
/// layer `source`'s own.
pub(crate) fn shared_rows(decoder: &Decoder, source: SublayerIndex, part: u32) -> Result<&PooledRows, PlanError> {
    match decoder
        .attention(source)
        .and_then(|owner| owner.history.get(part as usize))
        .map(|owner| &owner.rows)
    {
        Some(HistoryRows::Own(RowProducer::Pooled(rows))) => Ok(rows),
        _ => Err(PlanError::Topology(
            "a Reindex source names no earlier layer's own pooled rows",
        )),
    }
}

/// The candidates the indexer of the second source (part `part`) of the
/// attention sublayer at `site` scores: every unit; the pool it produces,
/// listed for the top of the indexers restricted to it (one top, or the
/// pool is refused by name; a pool none restricts to is not made); or the
/// pool it restricts to.
pub(crate) fn candidates(
    site: Option<DecoderSite<'_>>,
    part: u64,
    indexer: &Indexer,
) -> Result<CandidatesBinding, PlanError> {
    let site = || site.ok_or(PlanError::Topology("a candidate pool without its decoder"));
    match indexer.candidates {
        Candidates::All => Ok(CandidatesBinding::All),
        Candidates::Produce { blocks, block_units } => {
            let site = site()?;
            let mut tops = site
                .decoder
                .sublayers()
                .filter_map(|(index, _)| site.decoder.attention(index))
                .flat_map(|attention| &attention.history)
                .filter_map(|source| match &source.reads {
                    HistoryReads::Selected(Selection::Own(restricted)) => Some(restricted),
                    _ => None,
                })
                .filter(|restricted| {
                    restricted.candidates
                        == Candidates::Restrict {
                            source: site.index,
                            part,
                        }
                })
                .map(|restricted| restricted.top);
            let Some(top) = tops.next() else {
                return Ok(CandidatesBinding::All);
            };
            if tops.any(|other| other != top) {
                return Err(PlanError::Unsupported(
                    "indexers restricted to one candidate pool with differing tops",
                ));
            }
            Ok(CandidatesBinding::Produce(CandidatePool { blocks, block_units, top }))
        }
        Candidates::Restrict { source, part: producer_part } => {
            let site = site()?;
            match indexer_at(site.decoder, source, producer_part).map(|producer| &producer.candidates) {
                Some(Candidates::Produce { blocks, block_units }) => {
                    Ok(CandidatesBinding::Restrict(CandidatePool {
                        blocks: *blocks,
                        block_units: *block_units,
                        top: indexer.top,
                    }))
                }
                _ => Err(PlanError::Topology(
                    "a restricted indexer names no earlier candidate pool",
                )),
            }
        }
    }
}

/// The scores an indexer row of a pooled source of `rate` keeps (`N`) under
/// a `context` limit: a row at t < context lists the (t + 1) / rate rows
/// complete before it.
pub(crate) fn list_scores(context: u64, rate: u64) -> u64 {
    context.div_ceil(rate).max(1)
}

/// The trained roundings of an index-list source's own indexer as its
/// entries take them: its query rows' (`indexer_score`) and those of the
/// keys it writes (`indexer_keys`), none for keys it shares, which their
/// owner writes. The one reading of them for its binding
/// (`IndexerBinding`) and its graphs (`pooled::IndexBlock`).
pub(crate) fn indexer_roundings(indexer: &Indexer) -> (crate::planning::RoundingArgs, crate::planning::RoundingArgs) {
    let keys = match &indexer.keys {
        IndexerKeys::Latent { rounding, .. } => crate::planning::rounding_args(*rounding),
        IndexerKeys::Shared { .. } => crate::planning::RoundingArgs::NONE,
        // A selected read's pooled keys, which it admits unrounded.
        IndexerKeys::Pooled(keys) => crate::planning::rounding_args(keys.rounding),
    };
    (crate::planning::rounding_args(indexer.query.rounding), keys)
}

/// The key rounding the dense entries apply to `attention`'s prepared keys
/// (`KR` and its four scalars): its own projected rows' trained rounding,
/// or none.
fn key_rounding(attention: &Attention) -> RowRounding {
    match fresh_rows(attention) {
        FreshRows::Own(rows) => rows.rounding,
        FreshRows::Shared(_) => RowRounding::None,
    }
}

/// The attention forms the attention entries implement: a full query, or a
/// low-rank one composed of two projections (`graph::attention`), either
/// meeting the keys directly or absorbed per head by `project_rows`, a full or
/// grouped low-rank output projection (its groups' products by
/// `project_rows`, then the output projection over them), any output gate, a
/// query norm and a key norm each present or absent (`NQ`, `N`), values
/// projected, from the raw key, or the stored key row (`VK`, dense
/// histories only), an optional unweighted value norm, one norm epsilon,
/// owned histories in a token or window domain or a Shared layer's source
/// history, and any rotary table in half-split or adjacent pairs over the
/// leading or trailing dimensions (`RA`, `RT`) whose stored divisors
/// (checked at load, `check_rotary_divisors`) cover its pairs, with
/// the attended row of an ungated layer optionally turned back by the
/// inverse rotation (`RO`) ([`shape`] names each form it has no axis for).
/// Media rows attend
/// causally or bidirectionally (`operators::media_rows_bidirectional`). A
/// history is read whole or selected by an indexer (`HistoryReads`), whose
/// rotary is half-split leading.
pub(crate) fn admit(attention: &Attention, input_epsilon: f64) -> Result<(), PlanError> {
    // The entries read the first source by its visible spans and a second,
    // pooled one by its picks ([`picked_source`]); a Shared layer's first
    // source is its source's, admitted with the source. A rounded first
    // source holds stored keys (contract validation), which the dense
    // entries round as they prepare them (`KR`).
    for rows in pooled_sources(attention) {
        pooled_norm(rows)?;
        // `pool_rows` gates a pooled source's rows by their scores alone.
        if matches!(rows.pool, Pool::SoftmaxGated { position: Some(_), .. }) {
            return Err(PlanError::Unsupported("a pooled source's rows gated by place"));
        }
    }
    let picked = picked_source(attention)?;
    if picked.is_some() && !matches!(attention.fresh().reads, HistoryReads::Visible) {
        return Err(PlanError::Unsupported(
            "a selected first source beside a pooled source",
        ));
    }
    // A pooled plane holds one row per group, which every key head reads.
    if picked.is_some() && attention.kv_heads != 1 {
        return Err(PlanError::Unsupported(
            "a pooled source beside more than one key head",
        ));
    }
    head_norm_epsilon(attention, input_epsilon)?;
    if let AttentionGate::Interleaved {
        function: GateFunction::Silu,
    }
    | AttentionGate::Separate {
        function: GateFunction::Silu,
        ..
    } = &attention.gate
    {
        return Err(PlanError::Unsupported("SiLU attention gate"));
    }
    if let Rotary::Table {
        pairs,
        divisors: Some(divisors),
        ..
    } = &attention.rotary
    {
        if divisors.bases.len() != pairs.len() {
            return Err(PlanError::Topology(
                "rotary divisor bases disagree with the table's pairs",
            ));
        }
    }
    // A selected read's indexer orders keys by position: its rows attend
    // causally.
    if selected_read(&attention.fresh().reads)?.is_some()
        && attention.media_rows != MediaRowAttention::Causal
    {
        return Err(PlanError::Unsupported(
            "selected attention attending media rows bidirectionally",
        ));
    }
    let shape = geometry(0, attention)?;
    if shape.widths.width < 2 * shape.widths.rotary_pairs {
        return Err(PlanError::Topology("rotary pairs exceed the head width"));
    }
    // The entries turn the published attended row back, which a gate
    // would have already scaled (`attention.seismic`'s `output_rotary`).
    if shape.form.output_rotary && shape.form.gate != GateSpec::None {
        return Err(PlanError::Unsupported(
            "gated attention with an inverse output rotary",
        ));
    }
    Ok(())
}

/// How the decoder's attention layers attend media rows, per history
/// domain: a launch row reads one fresh span per history read, so the owned
/// layers of one domain attend media rows alike, and a Shared layer like its
/// source (Gemma: bidirectional on its window layers, causal on its full
/// ones). Without a vision component there are no media rows to attend.
pub(crate) fn admit_media(decoder: &Decoder, vision: bool) -> Result<(), PlanError> {
    if !vision {
        return Ok(());
    }
    let mut domains: Vec<(TokenDomain, MediaRowAttention)> = Vec::new();
    for (index, sublayer) in decoder.sublayers() {
        let Operator::Attention(attention) = &sublayer.op else {
            continue;
        };
        let differ = || {
            PlanError::Unsupported(
                "attention layers of one history attending media rows differently",
            )
        };
        match fresh_rows(attention) {
            FreshRows::Own(rows) => {
                match domains.iter().find(|(other, _)| *other == rows.domain) {
                    Some((_, form)) if *form != attention.media_rows => return Err(differ()),
                    Some(_) => {}
                    None => domains.push((rows.domain, attention.media_rows)),
                }
            }
            FreshRows::Shared(source) => {
                let Some(Operator::Attention(owner)) = decoder
                    .sublayers()
                    .find(|(candidate, _)| *candidate == source)
                    .map(|(_, sublayer)| &sublayer.op)
                else {
                    return Err(PlanError::Topology(
                        "a Shared layer's source is not attention",
                    ));
                };
                if owner.media_rows != attention.media_rows || source >= index {
                    return Err(differ());
                }
            }
        }
    }
    Ok(())
}

/// Check stored per-pair rotary divisors (`rope_freqs`) against the table the
/// family derived from headers: pair `p`'s frequency is `bases[p] / d_p`,
/// rounded to f32 where nonzero, and at most 1e-20 where the table leaves the
/// pair unrotated. The artifact is rejected otherwise.
pub(crate) fn check_rotary_divisors(
    pairs: &[RotaryPair],
    bases: &[f64],
    stored: &[f32],
) -> Result<(), String> {
    if stored.len() != pairs.len() || bases.len() != pairs.len() {
        return Err(format!(
            "{} stored rotary divisors for {} pairs",
            stored.len(),
            pairs.len()
        ));
    }
    for (index, ((pair, base), divisor)) in pairs.iter().zip(bases).zip(stored).enumerate() {
        if !divisor.is_finite() || *divisor <= 0.0 {
            return Err(format!(
                "rotary pair {index}: stored divisor {divisor} must be finite and positive"
            ));
        }
        let frequency = base / f64::from(*divisor);
        let matches = if pair.frequency == 0.0 {
            frequency <= 1e-20
        } else {
            frequency as f32 == pair.frequency as f32
        };
        if !matches {
            return Err(format!(
                "rotary pair {index}: the stored divisor {divisor} gives frequency {frequency}, \
                 the table {}",
                pair.frequency
            ));
        }
    }
    Ok(())
}

/// The attention entries' static axes of an attention operator over a
/// `hidden`-wide residual at `site`, its picks ([`picks`]) included: a
/// reused selection's are the indexer's it reuses, which only its decoder
/// names. Admission, which has no decoder, checks [`geometry`].
pub(crate) fn shape(
    hidden: u64,
    attention: &Attention,
    site: Option<DecoderSite<'_>>,
) -> Result<AttentionShape, PlanError> {
    let geometry = geometry(hidden, attention)?;
    Ok(AttentionShape {
        widths: AttentionWidths {
            picks: picks(attention, site)?,
            ..geometry.widths
        },
        ..geometry
    })
}

/// [`shape`]'s axes that the operator alone decides: every one but the picks
/// of a reused selection, which only its decoder knows (`picks` 0 here).
fn geometry(hidden: u64, attention: &Attention) -> Result<AttentionShape, PlanError> {
    if attention.kv_heads == 0 || attention.heads % attention.kv_heads != 0 {
        return Err(PlanError::Topology(
            "attention heads are not a multiple of its key/value heads",
        ));
    }
    let width = attention.width;
    let gate = match &attention.gate {
        AttentionGate::None => GateSpec::None,
        AttentionGate::Interleaved { .. } => GateSpec::Interleaved,
        AttentionGate::Separate { granularity, .. } => GateSpec::Separate(
            match granularity {
                GateGranularity::Element => SeparateGate::Element,
                GateGranularity::Head => SeparateGate::Head,
            },
            (),
        ),
    };
    // The rotary layout and output rotary (`RA`, `RT`, `RO`).
    let (rotary_adjacent, rotary_trailing, output_rotary) = match &attention.rotary {
        Rotary::None | Rotary::Interleaved { .. } => (false, false, false),
        // The inverse of no rotation is none.
        Rotary::Table {
            pairs,
            layout,
            output,
            ..
        } => (
            layout.pairs == RotaryPairing::Adjacent,
            layout.placement == RotaryPlacement::Trailing,
            *output == OutputRotary::Inverse && !pairs.is_empty(),
        ),
    };
    let query_norm = matches!(attention.query_norm, HeadNorm::Rms(_));
    let (key_value, key_norm, value_norm) = match fresh_rows(attention) {
        FreshRows::Own(rows) => (
            KeyValueSpec::Fresh {
                key: (),
                value: match rows.value {
                    ValueSource::Projected(_) => ValueSpec::Projected(()),
                    ValueSource::RawKey => ValueSpec::RawKey,
                    ValueSource::StoredKey => ValueSpec::StoredKey,
                },
            },
            matches!(rows.key_norm, HeadNorm::Rms(_)),
            matches!(rows.value_norm, ValueNorm::RmsUnweighted(_)),
        ),
        // A Shared layer projects no keys: its unread `N` is its `NQ`.
        FreshRows::Shared(_) => (KeyValueSpec::Shared, query_norm, false),
    };
    Ok(AttentionShape {
        form: AttentionForm {
            gate,
            key_value,
            query_norm,
            key_norm,
            value_norm,
            sinks: matches!(attention.sinks, AttentionSinks::Static(_)),
            rotary_adjacent,
            rotary_trailing,
            output_rotary,
            absorbed: matches!(attention.query_keys, QueryKeys::Absorbed { .. }).then_some(()),
        },
        widths: AttentionWidths {
            hidden,
            kv_heads: attention.kv_heads,
            group: attention.heads / attention.kv_heads,
            rotary_pairs: match &attention.rotary {
                Rotary::None => 0,
                Rotary::Interleaved { width, .. } => width / 2,
                Rotary::Table { pairs, .. } => pairs.len() as u64,
            },
            width,
            picks: 0,
        },
        key_rounding: crate::planning::rounding_args(key_rounding(attention)),
    })
}

/// The attention entries' `gate_function` code: 0 sigmoid, 1 softplus (and
/// 0 for an ungated operator, whose gate is never read). [`admit`] rejects
/// every other gate.
pub(crate) fn gate_function(attention: &Attention) -> i32 {
    let function = match &attention.gate {
        AttentionGate::None => return 0,
        AttentionGate::Interleaved { function } | AttentionGate::Separate { function, .. } => {
            function
        }
    };
    match function {
        GateFunction::Sigmoid => 0,
        GateFunction::Softplus => 1,
        GateFunction::Silu => unreachable!("admission rejects SiLU attention gates"),
    }
}

/// The one epsilon of an attention operator's query, key and value norms,
/// which the attention entries take as one argument. An operator without
/// head norms uses its input norm's (never read).
pub(crate) fn head_norm_epsilon(
    attention: &Attention,
    input_epsilon: f64,
) -> Result<f64, PlanError> {
    let mut epsilons = Vec::new();
    if let HeadNorm::Rms(norm) = &attention.query_norm {
        epsilons.push(norm.epsilon);
    }
    if let FreshRows::Own(rows) = fresh_rows(attention) {
        if let HeadNorm::Rms(norm) = &rows.key_norm {
            epsilons.push(norm.epsilon);
        }
        if let ValueNorm::RmsUnweighted(norm) = rows.value_norm {
            epsilons.push(norm.epsilon);
        }
    }
    match epsilons.split_first() {
        None => Ok(input_epsilon),
        Some((first, rest)) if rest.iter().all(|epsilon| epsilon == first) => Ok(*first),
        Some(_) => Err(PlanError::Unsupported(
            "attention head norms with differing epsilons",
        )),
    }
}

/// The weight kind of an attention operator's query projection: fused with
/// the gate rows when the gate is interleaved.
pub(crate) fn query_kind(attention: &Attention) -> WeightKind {
    match attention.gate {
        AttentionGate::Interleaved { .. } => WeightKind::QueryGate,
        AttentionGate::None | AttentionGate::Separate { .. } => WeightKind::Query,
    }
}

/// The weight kind the attention projection's query segment reads: the
/// query's ([`query_kind`]), or a low-rank query's `down`.
pub(crate) fn query_segment_kind(attention: &Attention) -> WeightKind {
    match &attention.query {
        QueryProjection::Full(_) => query_kind(attention),
        QueryProjection::LowRank { .. } => WeightKind::QueryDown,
    }
}

/// A low-rank query's rank and the epsilon of its `qr` norm; none for a
/// full query. The attention projection's query segment projects `rank`
/// rows, which the up projection normalizes with that epsilon.
pub(crate) fn low_rank_query(attention: &Attention) -> Option<(u64, f64)> {
    match &attention.query {
        QueryProjection::Full(_) => None,
        // `Decoder::validate` holds `down` to `[rank, hidden]`.
        QueryProjection::LowRank { down, norm, .. } => Some((down.shape[0], norm.epsilon)),
    }
}

/// The weights the operator binds, in the order its entries consume them.
pub(super) fn weights<'a>(attention: &'a Attention, push: &mut WeightPush<'_, 'a>) {
    match &attention.query {
        QueryProjection::Full(query) => push(query_kind(attention), query),
        QueryProjection::LowRank { down, norm, up } => {
            push(WeightKind::QueryDown, down);
            push(WeightKind::QueryDownNorm, &norm.weight);
            push(query_kind(attention), up);
        }
    }
    if let QueryKeys::Absorbed { weight, .. } = &attention.query_keys {
        push(WeightKind::QueryKeys, weight);
    }
    if let AttentionGate::Separate { weight, .. } = &attention.gate {
        push(WeightKind::AttentionGate, weight);
    }
    let own = match fresh_rows(attention) {
        FreshRows::Own(rows) => Some(rows),
        FreshRows::Shared(_) => None,
    };
    if let Some(rows) = own {
        push(WeightKind::Key, &rows.key);
        if let ValueSource::Projected(value) = &rows.value {
            push(WeightKind::Value, value);
        }
        if let Some(conv) = &rows.key_conv {
            push(WeightKind::KeyShortConv, &conv.weight);
            if let Some(dynamic) = &conv.dynamic {
                push(WeightKind::KeyShortConvDynamic, &dynamic.proj);
            }
        }
        if let Some(conv) = &rows.value_conv {
            push(WeightKind::ValueShortConv, &conv.weight);
            if let Some(dynamic) = &conv.dynamic {
                push(WeightKind::ValueShortConvDynamic, &dynamic.proj);
            }
        }
    }
    match &attention.query_norm {
        HeadNorm::Rms(norm) => push(WeightKind::QueryNorm, &norm.weight),
        HeadNorm::L2Clip {
            scale: Some(scale), ..
        } => push(WeightKind::QueryNorm, scale),
        HeadNorm::L2Clip { scale: None, .. } | HeadNorm::None => {}
    }
    if let Rotary::Table {
        divisors: Some(divisors),
        ..
    } = &attention.rotary
    {
        push(WeightKind::RotaryDivisors, &divisors.weight);
    }
    if let Some(rows) = own {
        match &rows.key_norm {
            HeadNorm::Rms(norm) => push(WeightKind::KeyNorm, &norm.weight),
            HeadNorm::L2Clip {
                scale: Some(scale), ..
            } => push(WeightKind::KeyNorm, scale),
            HeadNorm::L2Clip { scale: None, .. } | HeadNorm::None => {}
        }
    }
    if let Some(rel) = &attention.relative_bias {
        push(WeightKind::RelativeQuery, &rel.query_proj);
        match &rel.rel_clip {
            HeadNorm::Rms(norm) => push(WeightKind::RelativeQueryNorm, &norm.weight),
            HeadNorm::L2Clip {
                scale: Some(scale), ..
            } => push(WeightKind::RelativeQueryNorm, scale),
            HeadNorm::L2Clip { scale: None, .. } | HeadNorm::None => {}
        }
        push(WeightKind::RelativeBiasProjection, &rel.bias_proj);
    }
    // Every later source's own pooled rows, then each source's own indexer.
    for source in &attention.history {
        if let HistoryRows::Own(RowProducer::Pooled(rows)) = &source.rows {
            push(WeightKind::PooledProjection, &rows.projection);
            if let Pool::SoftmaxGated { gate, position } = &rows.pool {
                push(WeightKind::PooledGate, gate);
                if let Some(position) = position {
                    push(WeightKind::PooledGatePosition, position);
                }
            }
            match &rows.norm {
                PoolNorm::Pooled(norm) => push(WeightKind::PooledNorm, &norm.weight),
                PoolNorm::Token { norm, bias } => {
                    push(WeightKind::PooledNorm, &norm.weight);
                    push(WeightKind::PooledNormBias, bias);
                }
            }
        }
    }
    for source in &attention.history {
        let HistoryReads::Selected(Selection::Own(indexer)) = &source.reads else {
            continue;
        };
    if let Some(pre_norm) = &indexer.query.pre_norm {
            push(WeightKind::IndexerQueryPreNorm, &pre_norm.weight);
            push(WeightKind::IndexerQueryPreNormBias, &pre_norm.bias);
        }
        push(WeightKind::IndexerQuery, &indexer.query.projection);
        // Shared keys are their owner's, as are their weights.
        // The key norm's weight, and its bias when it has one.
        let key_norm = match &indexer.keys {
            IndexerKeys::Pooled(keys) => {
                push(WeightKind::IndexerKey, &keys.projection);
                if let Pool::SoftmaxGated { gate, position } = &keys.pool {
                    push(WeightKind::IndexerKeyGate, gate);
                    if let Some(position) = position {
                        push(WeightKind::IndexerKeyGatePosition, position);
                    }
                }
                Some(match &keys.norm {
                    PoolNorm::Pooled(norm) => (&norm.weight, None),
                    PoolNorm::Token { norm, bias } => (&norm.weight, Some(bias)),
                })
            }
            IndexerKeys::Latent {
                projection, norm, ..
            } => {
                push(WeightKind::IndexerKey, projection);
                Some((&norm.weight, None))
            }
            IndexerKeys::Shared { .. } => None,
        };
        if let HeadNorm::Rms(norm) = &indexer.query.norm {
            push(WeightKind::IndexerQueryNorm, &norm.weight);
        }
        if let Some((weight, bias)) = key_norm {
            push(WeightKind::IndexerKeyNorm, weight);
            if let Some(bias) = bias {
                push(WeightKind::IndexerKeyNormBias, bias);
            }
        }
        if let HeadWeights::Projected(weight) = &indexer.head_weights {
            push(WeightKind::IndexerHeadWeights, weight);
        }
    }
    match &attention.sinks {
        AttentionSinks::None => {}
        AttentionSinks::Static(sinks) | AttentionSinks::Dynamic(sinks) => {
            push(WeightKind::AttentionSinks, sinks);
        }
    }
    match &attention.output {
        OutputProjection::Full(output) => push(WeightKind::AttentionOutput, output),
        OutputProjection::GroupedLowRank { a, b, .. } => {
            push(WeightKind::AttentionOutputGrouped, a);
            push(WeightKind::AttentionOutput, b);
        }
    }
}

/// `project_rows`' axes of a grouped output's first product
/// (`OutputProjection::GroupedLowRank`'s block-diagonal `a`): each of its
/// groups projects a consecutive run of the attended row to `rank`; none
/// for a full output projection.
pub(crate) fn grouped_output(attention: &Attention) -> Option<GroupedOutputShape> {
    match &attention.output {
        OutputProjection::Full(_) => None,
        OutputProjection::GroupedLowRank { groups, rank, .. } => Some(GroupedOutputShape {
            groups: *groups,
            inputs: perchcore_family_contracts::grouped_output_columns(
                attention.heads * attention.width,
                *groups,
            )
            .unwrap_or_else(|error| unreachable!("validation splits a grouped output evenly: {error}")),
            rank: *rank,
        }),
    }
}

/// `project_rows`' axes of an absorbed query (`QueryKeys::Absorbed`): each
/// head's projected row through its own block of the weight into the
/// `W`-wide query the entries attend with; none for direct queries.
pub(crate) fn absorbed_query(attention: &Attention) -> Option<AbsorbedQueryShape> {
    match &attention.query_keys {
        QueryKeys::Direct => None,
        QueryKeys::Absorbed { width, .. } => Some(AbsorbedQueryShape {
            heads: attention.heads,
            width: *width,
            keys: attention.width,
        }),
    }
}

/// The static axes of a selected read in a decoder serving `context`
/// tokens; none for a read of every visible row.
pub(crate) fn selection_shape(attention: &Attention, context: u64) -> Option<SelectionShape> {
    admitted_selection(attention).map(|read| read_shape(read, context))
}

fn read_shape(read: SelectedRead<'_>, context: u64) -> SelectionShape {
    SelectionShape {
        block: read.keys.rate,
        // A row at position t < context reads units up to its tail's,
        // t / block: the bitmap covers them all.
        words: context / read.keys.rate / 32 + 1,
    }
}

/// A selected read's numerical parameters apart from its weights: its
/// keys' pooling and norm, and its indexer's.
fn selection_key(attention: &Attention) -> Result<Option<String>, PlanError> {
    selected_read(&attention.fresh().reads)?
        .map(|read| {
            let norm = match &read.keys.norm {
                PoolNorm::Pooled(norm) => format!("pooled {:?}", norm.epsilon),
                PoolNorm::Token { norm, .. } => format!("token {:?}", norm.epsilon),
            };
            let pool = match &read.keys.pool {
                Pool::Identity => "identity".to_string(),
                Pool::Mean => "mean".to_string(),
                Pool::SoftmaxGated { position, .. } => format!("gated {}", position.is_some()),
            };
            let query_norm = match &read.indexer.query.norm {
                HeadNorm::Rms(norm) => Some(norm.epsilon),
                HeadNorm::L2Clip { epsilon, .. } => Some(*epsilon),
                HeadNorm::None => None,
            };
            Ok(format!(
                "selected {} {pool} {norm} {:?} {query_norm:?} {}",
                read.keys.rate,
                read.indexer.query.input,
                indexer_key(None, 0, read.indexer)?,
            ))
        })
        .transpose()
}

/// An own indexer's numerical parameters apart from its weights and keys:
/// its heads, picks, scale, query form and the candidates it scores
/// ([`candidates`], resolved at `site`).
fn indexer_key(
    site: Option<DecoderSite<'_>>,
    part: u64,
    indexer: &Indexer,
) -> Result<String, PlanError> {
    Ok(format!(
        "{} {} {} {} {:?} {:?} {:?} {:?}",
        indexer.heads,
        indexer.width,
        indexer.top,
        indexer.scale,
        indexer.query.rounding,
        matches!(indexer.query.norm, HeadNorm::Rms(_)),
        matches!(indexer.head_weights, HeadWeights::Projected(_)),
        candidates(site, part, indexer)?,
    ))
}

/// A second source's numerical parameters apart from its weights: an own
/// source's pooling, rounding, keys and indexer; a Reindex source's rows
/// (whose keys are their owner's) and indexer; or the source a reused one
/// reads (which fixes its rows and picks).
fn picked_key(attention: &Attention, site: Option<DecoderSite<'_>>) -> Result<Option<String>, PlanError> {
    picked_source(attention)?
        .map(|source| {
            Ok(match source {
                PickedSource::Own { part, rows, indexer } => format!(
                    "own {} {} {:?} {:?} {:?} {}",
                    rows.rate,
                    pooled::gated(rows),
                    pooled_norm(rows)?.epsilon,
                    rows.rounding,
                    // [`picked_source`] admits latent keys alone.
                    match &indexer.keys {
                        IndexerKeys::Latent { norm, rounding, .. } => (norm.epsilon, *rounding),
                        IndexerKeys::Pooled(_) | IndexerKeys::Shared { .. } => {
                            unreachable!("picked_source admits an own source's latent keys alone")
                        }
                    },
                    indexer_key(site, u64::from(part), indexer)?,
                ),
                PickedSource::Reindex { source, part, indexer } => format!(
                    "reindex {source:?} {part} {}",
                    indexer_key(site, u64::from(part), indexer)?
                ),
                PickedSource::Reused { source, part, .. } => format!("reused {source:?} {part}"),
            })
        })
        .transpose()
}

/// Every numerical parameter of the operator a sealed graph holds apart from
/// its weights; its second source's candidate pool is resolved at `site`.
pub(super) fn shape_key(
    attention: &Attention,
    epsilon: f64,
    site: Option<DecoderSite<'_>>,
) -> Result<String, PlanError> {
    // A full query or output and a direct query add nothing, so every other
    // form's key is unchanged.
    let low_rank = low_rank_query(attention)
        .map(|(rank, epsilon)| format!(" low-rank query {rank} {epsilon:?}"))
        .unwrap_or_default();
    let grouped = grouped_output(attention)
        .map(|grouped| format!(" grouped output {grouped:?}"))
        .unwrap_or_default();
    let absorbed = absorbed_query(attention)
        .map(|absorbed| format!(" absorbed query {absorbed:?}"))
        .unwrap_or_default();
    Ok(format!(
        "attention {:?} {:?} {:?} {:?} {} {:?} {:?}{low_rank}{grouped}{absorbed}",
        geometry(0, attention)?,
        gate_function(attention),
        head_norm_epsilon(attention, epsilon)?,
        attention.rotary,
        attention.scale,
        selection_key(attention)?,
        picked_key(attention, site)?,
    ))
}

/// The program binding of an attention sublayer with `output` in a decoder
/// serving `context` tokens; `lookup` resolves the planned element of a role
/// in its scope. An absent projection segment binds a zero-row view of the
/// query weight.
pub(super) fn binding(
    attention: &Attention,
    output: &OutputForm,
    hidden: u64,
    context: u64,
    lookup: impl Fn(WeightKind) -> Result<Element, PlanError>,
    scalable: impl Fn(WeightKind) -> Result<ScalableWeight, PlanError>,
    activation: Element,
    history: KvCodec,
    site: Option<DecoderSite<'_>>,
) -> Result<AttentionBinding, PlanError> {
    let shape = shape(hidden, attention, site)?;
    // Every projection binds its second-level scale at its accumulator-scale
    // port (`attention_project`'s QS, GS, KS, VS, `attention_output`'s OS).
    let projection = |kind| scalable(kind).map(|weight| weight.element);
    // Rounded rows are stored in BF16 (`perchcore_state::history_codec`),
    // which the entries read as their activation element.
    if (shape.key_rounding.rounds() || shape.widths.picks > 0)
        && activation != Element::dense(DType::BF16)
    {
        return Err(PlanError::Unsupported(
            "rounded or pooled history rows under an activation other than BF16",
        ));
    }
    // An absorbed query and the latent rows it reads are held in the
    // activation element (precision.md, "Absorbed latent attention"): F16
    // would bound them by its range.
    let absorbed = absorbed_query(attention);
    if absorbed.is_some() && activation == Element::dense(DType::F16) {
        return Err(PlanError::Unsupported(
            "absorbed query keys under an F16 activation",
        ));
    }
    // An own indexer's binding: its query, head weights and candidates.
    let indexer_binding = |part: u32, indexer: &Indexer| {
        let (query_rounding, key_rounding) = indexer_roundings(indexer);
        let pre_norm = indexer
            .query
            .pre_norm
            .as_ref()
            .map(|_| {
                Ok::<_, PlanError>((
                    lookup(WeightKind::IndexerQueryPreNorm)?,
                    lookup(WeightKind::IndexerQueryPreNormBias)?,
                ))
            })
            .transpose()?;
        Ok::<_, PlanError>(IndexerBinding {
            input: indexer.query.input,
            pre_norm,
            heads: indexer.heads,
            width: indexer.width,
            top: indexer.top,
            query_norm: u64::from(matches!(indexer.query.norm, HeadNorm::Rms(_))),
            query: projection(WeightKind::IndexerQuery)?,
            head_weights: match indexer.head_weights {
                HeadWeights::Uniform => None,
                HeadWeights::Projected(_) => Some(projection(WeightKind::IndexerHeadWeights)?),
            },
            candidates: candidates(site, u64::from(part), indexer)?,
            query_rounding,
            key_rounding,
        })
    };
    let picked = match picked_source(attention)? {
        None => None,
        Some(PickedSource::Reused { .. }) => Some(PickedBinding::Reused),
        Some(PickedSource::Reindex { source, part, indexer }) => Some(PickedBinding::Reindex {
            source: source.block,
            part,
            indexer: indexer_binding(part, indexer)?,
        }),
        Some(PickedSource::Own { part, rows, indexer }) => {
            Some(PickedBinding::Own(PooledBinding {
                part,
                rate: rows.rate,
                projection: projection(WeightKind::PooledProjection)?,
                gate: match pooled::gated(rows) {
                    true => Some(projection(WeightKind::PooledGate)?),
                    false => None,
                },
                norm: lookup(WeightKind::PooledNorm)?,
                rounding: crate::planning::rounding_args(rows.rounding),
                key: projection(WeightKind::IndexerKey)?,
                key_norm: lookup(WeightKind::IndexerKeyNorm)?,
                indexer: indexer_binding(part, indexer)?,
            }))
        }
    };
    let query = projection(query_kind(attention))?;
    let selection = selected_read(&attention.fresh().reads)?
        .map(|read| {
            let gate = match read.keys.pool {
                Pool::SoftmaxGated { .. } => Some(projection(WeightKind::IndexerKeyGate)?),
                Pool::Mean | Pool::Identity => None,
            };
            Ok::<_, PlanError>(SelectionBinding {
                shape: read_shape(read, context),
                keys: SelectionKeysBinding {
                    projection: projection(WeightKind::IndexerKey)?,
                    gate,
                    place: matches!(read.keys.pool, Pool::SoftmaxGated { position: Some(_), .. }),
                    norm: lookup(WeightKind::IndexerKeyNorm)?,
                    token_norm: matches!(read.keys.norm, PoolNorm::Token { .. }),
                },
                indexer: indexer_binding(0, read.indexer)?,
            })
        })
        .transpose()?;
    let low_rank_query = low_rank_query(attention)
        .map(|(rank, _)| {
            Ok::<_, PlanError>(LowRankQueryBinding {
                rank,
                down: projection(WeightKind::QueryDown)?,
                norm: lookup(WeightKind::QueryDownNorm)?,
            })
        })
        .transpose()?;
    // The dense entries alone round keys and read an index-list source,
    // and such rows are stored dense whatever the policy (`history_codec`).
    let history = history_codec(attention, history, activation)?;
    if (shape.key_rounding.rounds() || shape.widths.picks > 0)
        && history.encoding() != HistoryEncoding::Dense
    {
        return Err(PlanError::Topology(
            "a rounded or index-list layer's history planned other than dense",
        ));
    }
    let gate = shape.form.gate.try_map(|()| projection(WeightKind::AttentionGate))?;
    let key_value = shape.form.key_value.try_map(
        |()| projection(WeightKind::Key),
        |()| projection(WeightKind::Value),
    )?;
    let absorbed = absorbed
        .map(|shape| {
            Ok::<_, PlanError>(AbsorbedQueryBinding {
                shape,
                element: projection(WeightKind::QueryKeys)?,
            })
        })
        .transpose()?;
    Ok(AttentionBinding {
        shape: AttentionShape {
            form: AttentionForm {
                gate,
                key_value,
                query_norm: shape.form.query_norm,
                key_norm: shape.form.key_norm,
                value_norm: shape.form.value_norm,
                sinks: shape.form.sinks,
                rotary_adjacent: shape.form.rotary_adjacent,
                rotary_trailing: shape.form.rotary_trailing,
                output_rotary: shape.form.output_rotary,
                absorbed,
            },
            widths: shape.widths,
            key_rounding: shape.key_rounding,
        },
        key_value_only: false,
        norm: lookup(WeightKind::InputNorm)?,
        query,
        low_rank_query,
        output: projection(WeightKind::AttentionOutput)?,
        activation,
        history,
        tail: tail(output, &lookup)?,
        selection,
        grouped: grouped_output(attention)
            .map(|shape| {
                Ok::<_, PlanError>(GroupedOutputBinding {
                    shape,
                    element: projection(WeightKind::AttentionOutputGrouped)?,
                })
            })
            .transpose()?,
        picked,
    })
}

/// The history codec `attention` reads under the storage policy `history`
/// (`perchcore_state::history_codec`, which state allocation shares).
fn history_codec(
    attention: &Attention,
    history: KvCodec,
    activation: Element,
) -> Result<CodecSpec, PlanError> {
    perchcore_state::history_codec(
        attention,
        history,
        activation
            .dtype()
            .ok_or(PlanError::Unsupported("attention activation dtype"))?,
    )
    .map_err(PlanError::InvalidDefinition)
}

/// The executor admits no Shared layer whose source's values are its stored
/// keys: a Shared layer's history codec is its own-value form
/// (`perchcore_state::history_codec`).
pub(crate) fn admit_shared(decoder: &Decoder) -> Result<(), PlanError> {
    for (_, sublayer) in decoder.sublayers() {
        let Operator::Attention(attention) = &sublayer.op else {
            continue;
        };
        let FreshRows::Shared(source) = fresh_rows(attention) else {
            continue;
        };
        let stored = decoder
            .sublayers()
            .find(|(candidate, _)| *candidate == source)
            .is_some_and(|(_, sublayer)| {
                matches!(
                    &sublayer.op,
                    Operator::Attention(owner) if matches!(
                        fresh_rows(owner),
                        FreshRows::Own(ProjectedRows { value: ValueSource::StoredKey, .. })
                    )
                )
            });
        if stored {
            return Err(PlanError::Unsupported(
                "a Shared attention layer reading stored-key values",
            ));
        }
    }
    Ok(())
}
