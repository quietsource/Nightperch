use crate::{
    BankComponent, CodecSpec, ComponentDescriptor, ComponentSpec, HistoryDomainLayout, KvCodec,
    LayerRef,
};
use perchcore_family_contracts::{
    ActivationDType, Attention, AttentionSinks, Block, CausalShortConv, Decoder, GatedDelta,
    HistoryReads, HistoryRows, Indexer, IndexerKeys, NGramInput, Operator, Pool, PooledRows,
    ProjectedRows, ResidualForm, RowProducer, RowRounding, Selection, ShortConv, StateSpace,
    TokenDomain, ValueSource,
};
use seismic::{DType, Element, SlabLayout, SlabRegion, Tensor};

pub const SLAB_ROW_TILE: usize = 256;
/// The most spans any history of a domain can present to one launch, so the
/// largest span class a store seals is 64.
pub const MAX_HISTORY_SPANS: usize = 63;

/// How a stored history domain pages its rows, whatever its slabs (see
/// [`history_pages`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HistoryPages {
    /// Rows of one page: the unit a history takes beyond its own tail page.
    pub page_rows: usize,
    /// The most spans a history of the domain presents to a launch.
    pub span_limit: usize,
}

impl HistoryPages {
    /// The rows a domain reserves for `rows` requested: whole pages, so every
    /// page is complete and a history's page demand is exactly what its
    /// claims take.
    pub fn reserved_rows(&self, rows: usize) -> Option<usize> {
        rows.checked_next_multiple_of(self.page_rows)
    }

    /// The bytes of one page of rows of `row_bytes`: the smallest slab the
    /// domain's store takes. A page's rows are whole [`SLAB_ROW_TILE`]s of
    /// whole-byte elements, so each plane of a slab of whole pages ends at
    /// a multiple of every plane's alignment and a slab is exactly its rows'
    /// bytes.
    pub fn page_bytes(&self, row_bytes: u64) -> Option<u64> {
        row_bytes.checked_mul(self.page_rows as u64)
    }

    /// The domain's slabs in a store of `granule`-byte granules, its rows
    /// `row_bytes` each: as many whole pages as fit one granule. Refused
    /// where a page exceeds the granule, which the store's granule rule
    /// never gives.
    pub fn in_granule(self, row_bytes: u64, granule: u64) -> Result<HistoryGeometry, String> {
        if row_bytes == 0 {
            return Err("history row must have storage".into());
        }
        let page_bytes = self.page_bytes(row_bytes).ok_or("history page bytes overflow")?;
        let slab_pages = usize::try_from(granule / page_bytes)
            .map_err(|_| "history slab row count exceeds host domain")?;
        if slab_pages == 0 {
            return Err(format!("a history page of {page_bytes} bytes exceeds the store's {granule}-byte granule"));
        }
        Ok(HistoryGeometry {
            page_rows: self.page_rows,
            slab_rows: slab_pages
                .checked_mul(self.page_rows)
                .ok_or("history slab row count exceeds host domain")?,
            span_limit: self.span_limit,
        })
    }
}

/// How one stored history domain places rows in its store's granules (see
/// [`history_geometry`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HistoryGeometry {
    /// Rows of one page: the unit a history takes beyond its own tail page.
    pub page_rows: usize,
    /// Rows of one slab: a whole number of pages.
    pub slab_rows: usize,
    /// The most spans a history of the domain presents to a launch.
    pub span_limit: usize,
}

/// The pages of a stored history domain whose histories hold at most
/// `row_limit` rows. `appended_rows` is the most rows one advance appends
/// that Shared readers of the domain see as history (0 without readers).
///
/// A history takes rows only in place after its end within its last page, or
/// as whole free pages, so every page it references is complete except its
/// first and last. It therefore presents at most `ceil(row_limit / page) + 1`
/// spans, plus `ceil(appended_rows / page) + 1` for rows a Shared or causal
/// compressed target reader sees appended within an advance. Pages are the
/// smallest multiple of [`SLAB_ROW_TILE`] keeping that at most
/// [`MAX_HISTORY_SPANS`].
pub fn history_pages(row_limit: usize, appended_rows: usize) -> HistoryPages {
    let span_limit = |page_rows: usize| {
        let appended = if appended_rows == 0 {
            0
        } else {
            appended_rows.div_ceil(page_rows) + 1
        };
        row_limit.div_ceil(page_rows) + 1 + appended
    };
    // No page below this many tiles meets the limit (each span holds at most
    // a page), so the search starts there and settles within a few tiles.
    let max_tiles = usize::MAX / SLAB_ROW_TILE;
    let total = row_limit as u128 + appended_rows as u128;
    let mut lo = ((total / (MAX_HISTORY_SPANS as u128 * SLAB_ROW_TILE as u128)) as usize)
        .clamp(1, max_tiles);
    let mut hi = max_tiles;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if span_limit(mid * SLAB_ROW_TILE) > MAX_HISTORY_SPANS {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let page_rows = lo * SLAB_ROW_TILE;
    HistoryPages { page_rows, span_limit: span_limit(page_rows) }
}

/// The placement geometry of a stored history domain of `row_bytes` rows in
/// a store of `granule`-byte granules: its pages ([`history_pages`]), a slab
/// of as many whole pages as fit the granule ([`HistoryPages::in_granule`]).
pub fn history_geometry(
    row_bytes: u64,
    row_limit: usize,
    appended_rows: usize,
    granule: u64,
) -> Result<HistoryGeometry, String> {
    history_pages(row_limit, appended_rows).in_granule(row_bytes, granule)
}

/// The free-page rows a history takes to append `count` rows when its last
/// page holds `in_place` more in place: whatever the last page cannot hold,
/// rounded up to whole pages of `page_rows`. The one rule of a history's
/// page demand (`StateStore::page_demand`, [`crate::state_bytes`]).
pub(crate) fn page_demand_rows(page_rows: usize, in_place: usize, count: usize) -> Option<usize> {
    count
        .saturating_sub(in_place)
        .div_ceil(page_rows)
        .checked_mul(page_rows)
}

/// The most pages a Window history occupies, its histories holding at most
/// `row_limit` rows at once ([`crate::HistoryDomainKind::row_limit`]): it
/// releases its rows before its window as it slides, so it holds its row
/// limit's pages and the partial page at its front that the slide leaves,
/// however long it grows. Plan, assessment and the ledger's claims size a
/// window history by it.
pub fn window_pages(page_rows: usize, row_limit: usize) -> usize {
    row_limit.div_ceil(page_rows) + 1
}

/// The slab regions of a recurrent bank of `specs`: one per component, a
/// bank a row of each. The layout a store's recurrent slabs take.
pub fn bank_regions(specs: &[ComponentSpec]) -> Vec<SlabRegion> {
    specs
        .iter()
        .map(|spec| SlabRegion {
            element: Element::dense(spec.dtype),
            row_shape: spec.shape.iter().map(|&size| size as u64).collect(),
        })
        .collect()
}

/// The bytes of a slab of `banks` banks of `regions` ([`bank_regions`]).
pub fn bank_slab_bytes(regions: &[SlabRegion], banks: u64) -> Result<u64, String> {
    SlabLayout::for_regions(banks, banks, regions)
        .map(|layout| layout.slab_bytes)
        .map_err(|error| format!("a recurrent slab: {error}"))
}

/// Banks of `regions` in one recurrent slab of a store of `granule`-byte
/// granules: as many as fit one granule. Refused where one bank's slab
/// exceeds the granule, which the store's granule rule never gives.
pub fn banks_per_slab(regions: &[SlabRegion], granule: u64) -> Result<usize, String> {
    let one = bank_slab_bytes(regions, 1)?;
    if one > granule {
        return Err(format!("a recurrent bank's {one}-byte slab exceeds the store's {granule}-byte granule"));
    }
    // A slab of `n` banks holds `n` banks' bytes and at most each plane's
    // alignment padding, so the most that fit is at most this, and within a
    // plane's padding of it.
    let bank_bytes = regions.iter().try_fold(0u64, |total, region| {
        let extents = std::iter::once(1).chain(region.row_shape.iter().copied()).collect::<Vec<_>>();
        Tensor::canonical_layout(region.element, &extents)
            .map_err(|error| format!("a recurrent slab: {error}"))
            .and_then(|(bytes, _)| total.checked_add(bytes).ok_or_else(|| "recurrent bank bytes overflow".to_owned()))
    })?;
    let mut banks = granule / bank_bytes.max(1);
    while banks > 1 && bank_slab_bytes(regions, banks)? > granule {
        banks -= 1;
    }
    usize::try_from(banks).map_err(|_| "recurrent slab bank count exceeds host domain".into())
}

/// The smallest slab each stored history domain takes: one page at `context`
/// and advances of at most `max_advance` rows.
pub fn history_smallest_slabs(
    domains: &[HistoryDomainLayout],
    context: usize,
    max_advance: usize,
) -> Result<Vec<SlabLayout>, crate::Error> {
    domains
        .iter()
        .filter(|domain| !domain.components().is_empty())
        .map(|domain| {
            let rows = domain.pages(domains, context, max_advance)?.page_rows as u64;
            Ok(SlabLayout::for_regions(rows, rows, &crate::slab_regions(domain.components()))?)
        })
        .collect()
}

/// The smallest slab a store's recurrent banks take: one bank of `recurrent`'s
/// components; `None` when `recurrent` is empty.
pub fn recurrent_smallest_slab(recurrent: &[ComponentSpec]) -> Result<Option<SlabLayout>, crate::Error> {
    if recurrent.is_empty() {
        return Ok(None);
    }
    Ok(Some(SlabLayout::for_regions(1, 1, &bank_regions(recurrent))?))
}

/// The smallest slab each of a store's slab stores takes, which its granule
/// holds at least: one page of each stored history domain of `domains` at
/// `context` and advances of at most `max_advance` rows, and one bank of
/// `recurrent`'s components. None for a store of neither.
pub fn smallest_slabs(
    domains: &[HistoryDomainLayout],
    recurrent: &[ComponentSpec],
    context: usize,
    max_advance: usize,
) -> Result<Vec<SlabLayout>, crate::Error> {
    let mut slabs = history_smallest_slabs(domains, context, max_advance)?;
    if let Some(recurrent) = recurrent_smallest_slab(recurrent)? {
        slabs.push(recurrent);
    }
    Ok(slabs)
}

/// Device-free state allocation plan derived from the family-neutral model
/// geometry. It is shared by every execution path; only the physical stage
/// that binds the resulting planes differs.
///
/// Target history is grouped into history domains: one Token domain, one
/// Window domain per distinct window, and one Shared domain per source layer,
/// in that order (each only when present), then the produced domains, per
/// distinct rate in order of first use: a Window of `rate − 1` rows (above
/// rate 1) holding pooled sources' incomplete groups and pooled indexer
/// keys' raw projections, and a Block of that rate holding pooled sources'
/// rows and indexer keys. Recurrent banks list each
/// recurrent block's components in block order: gated delta
/// `[window, state, tape]`, short convolution `[window]`, state space
/// `[window, state, tape]`, then an n-gram input's `[window]` after its
/// block's mixer's. `target_recurrent` is their physical form.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelStateLayout {
    pub target_history: Vec<HistoryDomainLayout>,
    pub target_banks: Vec<BankComponent>,
    pub target_recurrent: Vec<ComponentSpec>,
    pub head_history: Vec<HistoryDomainLayout>,
}

impl ModelStateLayout {
    /// `drafter` is the blocks of the selected drafter, if any (an embedded
    /// head's blocks, or a separate draft's layers). `tape_rows` is the most
    /// speculative rows a recurrent bank records after its published state
    /// (the planned draft width; 0 without drafting).
    ///
    /// A target history component is named by its decoder block and a
    /// drafter component by its drafter block; a block holds at most one
    /// stateful mixer, and its n-gram input's bank follows the mixer's.
    /// Drafter history is grouped into domains as the
    /// target's is.
    pub fn derive(
        decoder: &Decoder,
        drafter: &[&Block],
        target_codec: KvCodec,
        tape_rows: usize,
    ) -> Result<Self, String> {
        let activation = activation_dtype(decoder.activation_dtype);
        let mut target_history = HistoryDomains::default();
        let mut target_banks = Vec::new();
        for (index, block) in decoder.blocks.iter().enumerate() {
            for stateful in block_state(block, decoder.hidden)? {
                match stateful {
                    Stateful::Attention(attention) => target_history.attention(
                        layer(index)?,
                        attention,
                        target_codec,
                        activation,
                        Owner::Target,
                    )?,
                    Stateful::GatedDelta(delta) => {
                        target_banks.extend(delta_bank(delta, activation)?)
                    }
                    Stateful::ShortConv(convolution) => {
                        target_banks.push(short_convolution_bank(convolution)?)
                    }
                    Stateful::CausalShortConv { conv, channels } => {
                        target_banks.push(causal_short_conv_bank(conv, channels)?)
                    }
                    Stateful::StateSpace(space) => {
                        target_banks.extend(state_space_bank(space, activation)?)
                    }
                    Stateful::NGram(input) => target_banks.extend(ngram_bank(decoder, input)?),
                }
            }
        }
        let target_recurrent = target_banks
            .iter()
            .map(|component| component.spec(tape_rows))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| error.to_string())?;

        let mut head_history = HistoryDomains::default();
        for (index, block) in drafter.iter().enumerate() {
            match block_state(block, decoder.hidden)?.as_slice() {
                // Drafter history stays dense whatever the target codec: the
                // drafters' attention reads dense planes only. A drafter
                // keeps every source's own state, its indexer's too.
                [Stateful::Attention(attention)] => {
                    if attention
                        .history
                        .iter()
                        .any(|source| matches!(source.rows, HistoryRows::Shared { .. }))
                    {
                        return Err("a drafter block must own its attention history".into());
                    }
                    head_history.attention(
                        layer(index)?,
                        attention,
                        KvCodec::Dense,
                        activation,
                        Owner::Head,
                    )?
                }
                _ => {
                    return Err("a drafter block must hold exactly one owned attention history".into());
                }
            }
        }

        Ok(Self {
            target_history: target_history.into_layouts(),
            target_banks,
            target_recurrent,
            head_history: head_history.into_layouts(),
        })
    }
}

/// Target history components grouped by domain as blocks are visited.
#[derive(Default)]
struct HistoryDomains {
    token: Vec<ComponentDescriptor>,
    windows: Vec<(usize, Vec<ComponentDescriptor>)>,
    shared: Vec<(LayerRef, Vec<LayerRef>)>,
    /// The produced domains of each rate, in order of first use: the
    /// incomplete groups' components (a Window of `rate − 1` rows, empty at
    /// rate 1) and the rows' and keys' (a Block of that rate).
    produced: Vec<Produced>,
}

/// The produced components of one rate.
struct Produced {
    rate: usize,
    window: Vec<ComponentDescriptor>,
    block: Vec<ComponentDescriptor>,
}

impl HistoryDomains {
    /// Target block `block`'s attention: each source's state, in source
    /// order. Part 0 is projected (validation keeps a pooled source out of
    /// the first place): its rows are `Target(block)`'s, under `codec`
    /// unless the model rounds them. A later part is pooled: its rows are
    /// `Pooled { block, part }`'s (`HeadPooled` in a head's). A Shared source's rows, and an indexer's
    /// Shared keys, are their owner's. A source's own indexer keeping its
    /// own keys keeps them as `IndexKeys { block, part }` (`HeadIndexKeys`).
    fn attention(
        &mut self,
        block: u32,
        attention: &Attention,
        codec: KvCodec,
        activation: DType,
        owner: Owner,
    ) -> Result<(), String> {
        for (part, source) in attention.history.iter().enumerate() {
            let part = u32::try_from(part).map_err(|_| "history source index".to_string())?;
            let layer = owner.source(block, part);
            match &source.rows {
                HistoryRows::Own(RowProducer::Projected(rows)) => {
                    self.own(rows.domain, history_component(attention, layer, codec, activation)?)?
                }
                HistoryRows::Own(RowProducer::Pooled(rows)) => {
                    self.pool(layer, rows, attention.width, activation)?
                }
                HistoryRows::Shared {
                    source,
                    part: source_part,
                } => {
                    let source_part = u32::try_from(*source_part)
                        .map_err(|_| "history source index".to_string())?;
                    self.share(owner.source(source.block, source_part), layer);
                }
            }
            match &source.reads {
                HistoryReads::Selected(Selection::Own(indexer))
                    if !matches!(indexer.keys, IndexerKeys::Shared { .. }) =>
                {
                    self.index(owner.keys(block, part), indexer, &source.rows)?
                }
                HistoryReads::Visible | HistoryReads::Selected(_) => {}
            }
        }
        Ok(())
    }

    /// A pooled source's state: at rate > 1 each pending token's F32
    /// projection (and, gated, its F32 gate scores beside it) with its
    /// coordinates, in the rate's Window; its rows, one `width` head each,
    /// in the rate's Block, in BF16 when the model rounds them (every
    /// rounding's values are exact in BF16) and in the activation dtype
    /// otherwise.
    fn pool(
        &mut self,
        layer: LayerRef,
        rows: &PooledRows,
        width: u64,
        activation: DType,
    ) -> Result<(), String> {
        let rate = host(rows.rate, "pooled source rate")?;
        let width = host(width, "pooled source width")?;
        let window = pending(layer, &rows.pool, width)?;
        let dtype = match rows.rounding {
            RowRounding::None => activation,
            RowRounding::Block(_) => DType::BF16,
        };
        let block = ComponentDescriptor::model_history(
            layer,
            CodecSpec::stored_key(dtype, width),
            1,
        )
        .map_err(|error| error.to_string())?;
        self.produce(rate, window, block)
    }

    /// The keys of an indexer selecting `rows`:
    /// - pooled keys over a token source (Qwen4's, GLM's): each pending
    ///   token's F32 key row (gated, with its gate scores beside it) with
    ///   its coordinates in the rate's Window, as a pooled source's
    ///   ([`pending`]), and each group's key of `width` F32 values in the
    ///   rate's Block (the indexer scores in F32, as the reference does);
    /// - keys of the layer's pooled source's rows: one row per source row,
    ///   in the source's Block, so its rows are the source's, in F32.
    fn index(
        &mut self,
        keys: LayerRef,
        indexer: &Indexer,
        rows: &HistoryRows,
    ) -> Result<(), String> {
        let width = host(indexer.width, "indexer width")?;
        let component = |dtype, coordinates| {
            ComponentDescriptor::produced(keys, dtype, width, coordinates)
                .map_err(|error| error.to_string())
        };
        match (&indexer.keys, rows) {
            // A rounding would be state no indexer form keeps.
            (
                IndexerKeys::Pooled(
                    pooled @ PooledRows {
                        rounding: RowRounding::None,
                        ..
                    },
                ),
                _,
            ) => {
                let rate = host(pooled.rate, "selection block")?;
                let window = pending(keys, &pooled.pool, width)?;
                if rate == 1 {
                    if window.is_some() {
                        return Err("rate-1 pooled indexer keys cannot keep a pending window".into());
                    }
                } else if rate < 2 || window.is_none() {
                    return Err("pooled indexer keys at rate >= 2 require pending tokens".into());
                }
                self.produce(rate, window, component(DType::F32, false)?)
            }
            (IndexerKeys::Pooled(_), _) => {
                Err("rounded pooled indexer keys have no state layout".into())
            }
            // F32 holds a rounded key's values exactly, and the scoring
            // entry reads one key element (`indexer_score`).
            (IndexerKeys::Latent { .. }, HistoryRows::Own(RowProducer::Pooled(pooled))) => {
                let rate = host(pooled.rate, "pooled source rate")?;
                self.produce(rate, None, component(DType::F32, false)?)
            }
            (IndexerKeys::Latent { .. }, _) => {
                Err("latent indexer keys over rows the layer does not pool".into())
            }
            (IndexerKeys::Shared { .. }, _) => Err("shared indexer keys are their owner's state".into()),
        }
    }

    fn produce(
        &mut self,
        rate: usize,
        window: Option<ComponentDescriptor>,
        block: ComponentDescriptor,
    ) -> Result<(), String> {
        if rate == 0 || (rate == 1 && window.is_some()) {
            return Err("produced rows of an invalid rate".into());
        }
        let produced = match self.produced.iter_mut().position(|produced| produced.rate == rate) {
            Some(index) => &mut self.produced[index],
            None => {
                self.produced.push(Produced {
                    rate,
                    window: Vec::new(),
                    block: Vec::new(),
                });
                self.produced.last_mut().expect("just pushed")
            }
        };
        produced.window.extend(window);
        produced.block.push(block);
        Ok(())
    }

    fn own(&mut self, domain: TokenDomain, component: ComponentDescriptor) -> Result<(), String> {
        match domain {
            TokenDomain::Token => self.token.push(component),
            TokenDomain::Window { tokens } => {
                let rows = host(tokens, "attention window")?;
                match self.windows.iter_mut().find(|(window, _)| *window == rows) {
                    Some((_, components)) => components.push(component),
                    None => self.windows.push((rows, vec![component])),
                }
            }
        }
        Ok(())
    }

    fn share(&mut self, source: LayerRef, layer: LayerRef) {
        match self.shared.iter_mut().find(|(owner, _)| *owner == source) {
            Some((_, layers)) => layers.push(layer),
            None => self.shared.push((source, vec![layer])),
        }
    }

    fn into_layouts(self) -> Vec<HistoryDomainLayout> {
        let token = (!self.token.is_empty()).then_some(HistoryDomainLayout::Token {
            components: self.token,
        });
        token
            .into_iter()
            .chain(
                self.windows
                    .into_iter()
                    .map(|(rows, components)| HistoryDomainLayout::Window { rows, components }),
            )
            .chain(
                self.shared
                    .into_iter()
                    .map(|(source, layers)| HistoryDomainLayout::Shared { source, layers }),
            )
            .chain(self.produced.into_iter().flat_map(|produced| {
                let window = (!produced.window.is_empty()).then(|| HistoryDomainLayout::Window {
                    rows: produced.rate - 1,
                    components: produced.window,
                });
                window.into_iter().chain([HistoryDomainLayout::Block {
                    rate: produced.rate,
                    components: produced.block,
                }])
            }))
            .collect()
    }
}

/// The state one stateful sublayer keeps.
enum Stateful<'a> {
    Attention(&'a Attention),
    GatedDelta(&'a GatedDelta),
    ShortConv(&'a ShortConv),
    CausalShortConv {
        conv: &'a CausalShortConv,
        channels: u64,
    },
    StateSpace(&'a StateSpace),
    NGram(&'a NGramInput),
}

/// The state a block keeps, in sublayer order: at most one mixer's (an
/// attention history or a recurrent bank), any causal short-convolution
/// windows on keys/values/sublayer outputs, and the n-gram input's bank.
fn block_state(block: &Block, hidden: u64) -> Result<Vec<Stateful<'_>>, String> {
    let mut state = Vec::new();
    let mut mixers = 0;
    for sublayer in &block.sublayers {
        match &sublayer.op {
            Operator::Attention(attention) => {
                mixers += 1;
                if mixers > 1 {
                    return Err("a block holds more than one stateful mixer".into());
                }
                state.push(Stateful::Attention(attention));
                if let Some(rows) = projected_rows(attention) {
                    let kv_channels = attention
                        .kv_heads
                        .checked_mul(attention.width)
                        .ok_or("attention KV channels overflow")?;
                    if let Some(conv) = &rows.key_conv {
                        state.push(Stateful::CausalShortConv {
                            conv,
                            channels: kv_channels,
                        });
                    }
                    if let Some(conv) = &rows.value_conv {
                        state.push(Stateful::CausalShortConv {
                            conv,
                            channels: kv_channels,
                        });
                    }
                }
            }
            Operator::GatedDelta(delta) => {
                mixers += 1;
                if mixers > 1 {
                    return Err("a block holds more than one stateful mixer".into());
                }
                state.push(Stateful::GatedDelta(delta));
            }
            Operator::ShortConv(convolution) => {
                mixers += 1;
                if mixers > 1 {
                    return Err("a block holds more than one stateful mixer".into());
                }
                state.push(Stateful::ShortConv(convolution));
            }
            Operator::StateSpace(space) => {
                mixers += 1;
                if mixers > 1 {
                    return Err("a block holds more than one stateful mixer".into());
                }
                state.push(Stateful::StateSpace(space));
            }
            Operator::NGramInput(input) => {
                state.push(Stateful::NGram(input));
            }
            Operator::DenseFfn(_) | Operator::RoutedFfn(_) | Operator::PerLayerInput(_) => {}
            Operator::Parallel(branches)
                if branches.iter().all(|branch| {
                    matches!(
                        branch.op,
                        Operator::DenseFfn(_) | Operator::RoutedFfn(_) | Operator::PerLayerInput(_)
                    )
                }) => {}
            op @ Operator::Parallel(_) => {
                return Err(format!("{} state has no layout yet", op.name()));
            }
        }
        if let Some(conv) = &sublayer.post_conv {
            state.push(Stateful::CausalShortConv {
                conv,
                channels: hidden,
            });
        }
    }
    Ok(state)
}

/// The component of an attention layer's first source, its own projected
/// rows: in the host's policy, or the model's own store ([`model_store`]).
fn history_component(
    attention: &Attention,
    layer: LayerRef,
    codec: KvCodec,
    activation: DType,
) -> Result<ComponentDescriptor, String> {
    let kv_heads = host(attention.kv_heads, "attention KV heads")?;
    let spec = history_codec(attention, codec, activation)?;
    let component = if model_store(attention) {
        ComponentDescriptor::model_history(layer, spec, kv_heads)
    } else {
        ComponentDescriptor::new(layer, spec, kv_heads)
    };
    component.map_err(|error| error.to_string())
}

/// Whether an attention layer's first source holds the model's own dense
/// store whatever the host policy: rows the model rounds
/// (`RowRounding::Block`, stored-key by validation), stored-key rows
/// (`ValueSource::StoredKey`; stored keys are dense only), and a layer's
/// rows beside an index-list source, which only the dense entries read.
/// The codec ([`history_codec`]), the component's role and the policy's
/// refusal of a lossy codec ([`kv_codec_policy`]) all follow it.
fn model_store(attention: &Attention) -> bool {
    attention.history.len() > 1
        || attention.relative_bias.is_some()
        || matches!(attention.sinks, AttentionSinks::Dynamic(_))
        || projected_rows(attention).is_some_and(|rows| {
            rows.rounding != RowRounding::None
                || rows.value == ValueSource::StoredKey
                || rows.key_conv.is_some()
                || rows.value_conv.is_some()
        })
}

/// The codec of the rows an attention layer's first source holds (the
/// source its fresh rows join), under the host's storage policy `codec`
/// with dense planes in `activation`: per head, its key and its value's own
/// vector, or for stored-key values (`ValueSource::StoredKey`) the dense key
/// alone. The model's own store ([`model_store`]) is dense whatever
/// `codec` ([`kv_codec_policy`] refuses a lossy policy named for it): rows
/// the model rounds in BF16, which holds every rounded value exactly, the
/// others in `activation`. `codec` governs the other unrounded per-token
/// rows alone; pooled sources' rows keep their own store too
/// (`ModelStateLayout::derive`). State allocation and the attention entries
/// both take it from here. A Shared layer reads its source's rows, of its
/// width; the executor admits no Shared reader of stored keys
/// (`operators::attention::admit_shared`).
pub fn history_codec(
    attention: &Attention,
    codec: KvCodec,
    activation: DType,
) -> Result<CodecSpec, String> {
    let width = host(attention.width, "attention head width")?;
    let codec = if model_store(attention) { KvCodec::Dense } else { codec };
    let spec = match projected_rows(attention) {
        Some(ProjectedRows {
            rounding: RowRounding::Block(_),
            ..
        }) => CodecSpec::stored_key(DType::BF16, width),
        Some(ProjectedRows {
            value: ValueSource::StoredKey,
            ..
        }) => CodecSpec::stored_key(activation, width),
        Some(_) | None => codec.spec(activation, width, width),
    };
    spec.validate().map_err(|error| error.to_string())
}

/// The host's KV policy for `decoder`'s unrounded per-token history:
/// `requested` when named, else the serving default ([`KvCodec::AffineK8V4`]).
/// The model's own store ([`model_store`]) stays dense under either
/// ([`history_codec`]); a lossy policy named for a model with such rows is
/// refused, since it can't apply to them and is never silently replaced,
/// so such a model's default is the one policy it admits, dense: the policy
/// its store identifies as (`advance::identify_codec`).
pub fn kv_codec_policy(decoder: &Decoder, requested: Option<KvCodec>) -> Result<KvCodec, String> {
    let own_store = decoder.blocks.iter().flat_map(|block| &block.sublayers).any(|sublayer| {
        matches!(&sublayer.op, Operator::Attention(attention) if model_store(attention))
    });
    match requested {
        None if own_store => Ok(KvCodec::Dense),
        None => Ok(KvCodec::AffineK8V4),
        Some(codec) if own_store && codec != KvCodec::Dense => {
            Err("a lossy KV codec over the model's dense-only history rows".into())
        }
        Some(codec) => Ok(codec),
    }
}

/// The Window component of `layer`'s pending tokens under `pool` over rows
/// of `width` (`pool_rows`' `window_rows`): each token's F32 row, gated with
/// its F32 gate scores beside it, and its coordinates; none at rate 1.
fn pending(layer: LayerRef, pool: &Pool, width: usize) -> Result<Option<ComponentDescriptor>, String> {
    let pending = match pool {
        Pool::Identity => return Ok(None),
        Pool::Mean => width,
        Pool::SoftmaxGated { .. } => width
            .checked_mul(2)
            .ok_or("pooled source width arithmetic overflow")?,
    };
    ComponentDescriptor::produced(layer, DType::F32, pending, true)
        .map(Some)
        .map_err(|error| error.to_string())
}

/// Whose store an attention block's state is kept in: a target block's, or
/// a draft head block's (whose `block` is its index among the head's blocks).
#[derive(Clone, Copy)]
enum Owner {
    Target,
    Head,
}

impl Owner {
    /// The state layer of the block's history source `part`: its token rows
    /// (part 0) or its pooled rows.
    fn source(self, block: u32, part: u32) -> LayerRef {
        match (self, part) {
            (Self::Target, 0) => LayerRef::Target(block),
            (Self::Head, 0) => LayerRef::Head(block),
            (Self::Target, part) => LayerRef::Pooled { block, part },
            (Self::Head, part) => LayerRef::HeadPooled { block, part },
        }
    }

    /// The state layer of the keys of the indexer selecting source `part`.
    fn keys(self, block: u32, part: u32) -> LayerRef {
        match self {
            Self::Target => LayerRef::IndexKeys { block, part },
            Self::Head => LayerRef::HeadIndexKeys { block, part },
        }
    }
}

/// An attention layer's own projected rows (its first source's), if it
/// owns them.
fn projected_rows(attention: &Attention) -> Option<&ProjectedRows> {
    match &attention.fresh().rows {
        HistoryRows::Own(RowProducer::Projected(rows)) => Some(rows),
        HistoryRows::Own(RowProducer::Pooled(_)) | HistoryRows::Shared { .. } => None,
    }
}

fn activation_dtype(dtype: ActivationDType) -> DType {
    match dtype {
        ActivationDType::F16 => DType::F16,
        ActivationDType::BF16 => DType::BF16,
    }
}

/// A gated delta layer's bank components, in the order the state entries
/// take them (`recurrent.seismic`): the window (C - 1 raw rows before the
/// state, then the raw rows of the tape), the delta state, and the tape of
/// the rows after the state (innovations, keys, decays).
fn delta_bank(recurrent: &GatedDelta, activation: DType) -> Result<[BankComponent; 3], String> {
    let width = host(recurrent.width, "recurrent head width")?;
    let value_width = host(recurrent.value_width(), "recurrent value width")?;
    let value_heads = host(recurrent.value_heads, "recurrent value heads")?;
    let householder_steps = host(recurrent.householder_steps, "recurrent householder steps")?;
    // The window stores raw projection rows, already rounded, in activation
    // precision.
    Ok([
        BankComponent::ConvWindow {
            width: host(recurrent.convolution_width, "recurrent convolution width")?,
            channels: host(
                recurrent.channels().map_err(|error| error.to_string())?,
                "recurrent channels",
            )?,
            dtype: activation,
        },
        BankComponent::DeltaState {
            heads: value_heads,
            value_width,
            width,
        },
        BankComponent::DeltaTape {
            value_heads,
            key_heads: host(recurrent.key_heads, "recurrent key heads")?,
            width,
            value_width,
            decay_width: host(recurrent.decay_width(), "recurrent decay width")?,
            householder_steps,
        },
    ])
}

/// The n-gram input's bank components, in the order its entries take them:
/// with a convolution, its window of u rows (`ngram_inject`), F32, over the
/// decoder's S * H stream channels, `dilation (kernel - 1)` rows before the
/// state (a dense window of that reach plus one); then its token window
/// (`ngram_rows`), the sequence's `context` tokens before the state, each
/// stored as token + 1 in one U32 channel so the zero seed holds no token.
fn ngram_bank(decoder: &Decoder, input: &NGramInput) -> Result<Vec<BankComponent>, String> {
    let ResidualForm::HyperConnections(streams) = &decoder.residual else {
        return Err("an n-gram input without residual streams".into());
    };
    let mut bank = Vec::with_capacity(2);
    if let Some(mixing) = &input.mixing {
        let reach = mixing
            .dilation
            .checked_mul(
                mixing
                    .kernel
                    .checked_sub(1)
                    .ok_or("n-gram kernel must be positive")?,
            )
            .ok_or("n-gram reach overflows")?;
        bank.push(BankComponent::ConvWindow {
            width: host(reach + 1, "n-gram convolution reach")?,
            channels: host(
                streams
                    .streams
                    .checked_mul(decoder.hidden)
                    .ok_or("n-gram channels overflow")?,
                "n-gram channels",
            )?,
            dtype: DType::F32,
        });
    }
    bank.push(BankComponent::ConvWindow {
        width: host(
            input
                .hash
                .context
                .checked_add(1)
                .ok_or("n-gram context overflows")?,
            "n-gram context",
        )?,
        channels: 1,
        dtype: DType::U32,
    });
    Ok(bank)
}

/// A short convolution's bank: its window of `u = B⊙X` rows, stored F32 so
/// the product is not rounded before the taps' sum.
fn short_convolution_bank(convolution: &ShortConv) -> Result<BankComponent, String> {
    Ok(BankComponent::ConvWindow {
        width: host(convolution.width, "short convolution width")?,
        channels: host(convolution.channels, "short convolution channels")?,
        dtype: DType::F32,
    })
}

/// A generalized causal short convolution's bank (`CausalShortConv`): its
/// window of `kernel_size - 1` past frames plus tape rows in F32.
fn causal_short_conv_bank(
    convolution: &CausalShortConv,
    channels: u64,
) -> Result<BankComponent, String> {
    Ok(BankComponent::ConvWindow {
        width: host(convolution.kernel_size, "causal short convolution width")?,
        channels: host(channels, "causal short convolution channels")?,
        dtype: DType::F32,
    })
}

/// A Mamba-2 layer's bank: the window of raw `xBC` projection rows in
/// activation precision, the F32 state, and the tape of the additive rule.
fn state_space_bank(space: &StateSpace, activation: DType) -> Result<[BankComponent; 3], String> {
    let heads = host(space.heads, "state space heads")?;
    let head_width = host(space.head_width, "state space head width")?;
    let state_width = host(space.state, "state space state width")?;
    Ok([
        BankComponent::ConvWindow {
            width: host(space.convolution_width, "state space convolution width")?,
            channels: host(
                space.channels().map_err(|error| error.to_string())?,
                "state space channels",
            )?,
            dtype: activation,
        },
        BankComponent::SsmState {
            heads,
            head_width,
            state_width,
        },
        BankComponent::SsmTape {
            heads,
            head_width,
            groups: host(space.groups, "state space groups")?,
            state_width,
        },
    ])
}

fn host(value: u64, field: &str) -> Result<usize, String> {
    usize::try_from(value).map_err(|_| format!("{field} exceeds the host domain"))
}

fn layer(index: usize) -> Result<u32, String> {
    u32::try_from(index).map_err(|_| "model layer index exceeds u32".into())
}
