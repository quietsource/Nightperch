//! Request-local generation controls that restrict selection independently of
//! any output grammar: end-of-generation suppression and the hard reasoning
//! budget. Both compose with the request's grammar constraint as one
//! [`Constraint`], so every selection path (prefill completion, forced runs,
//! proposals and verification) observes them without a second mechanism.
use crate::{Constraint, TokenId};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, sync::Arc};

/// Whether the model's end-of-generation tokens terminate the request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EndOfGeneration {
    /// A selected stop token finishes the request.
    #[default]
    Stop,
    /// Stop tokens are never selected; the request ends at its token or
    /// context limit (`ignore_eos`).
    Suppress,
}

/// An engine-enforced cap on reasoning tokens. Reasoning is delimited by the
/// template's start and end tag token sequences; once `tokens` reasoning
/// tokens have been accepted without the model closing reasoning itself, the
/// end sequence is forced. There is no automatic mapping from reasoning effort
/// to a budget: a budget exists only when the caller requested one.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReasoningBudget {
    pub tokens: u32,
    pub start: Vec<TokenId>,
    pub end: Vec<TokenId>,
    /// The prompt already opened reasoning (the generation prefix ends with the
    /// start tag), so counting begins with the first generated token.
    pub open: bool,
}

impl ReasoningBudget {
    pub fn validate(&self, vocabulary: usize) -> Result<(), String> {
        if self.tokens == 0
            || self.start.is_empty()
            || self.end.is_empty()
            || self
                .start
                .iter()
                .chain(&self.end)
                .any(|token| token.0 as usize >= vocabulary)
        {
            return Err("reasoning budget requires positive tokens and in-vocabulary tags".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// Reasoning has not started; the start tag may still open it.
    Before,
    /// Reasoning is open with this many counted tokens.
    Reasoning(u32),
    /// The budget is spent; this many end-tag tokens were already forced.
    Closing(usize),
    /// Reasoning closed; the budget no longer restricts selection.
    After,
}

#[derive(Clone)]
struct Budget {
    spec: Arc<ReasoningBudget>,
    phase: Phase,
    /// Recent tokens, bounded by the longest tag, for tag recognition.
    recent: Vec<TokenId>,
}

impl Budget {
    fn new(spec: ReasoningBudget) -> Self {
        let phase = if spec.open {
            Phase::Reasoning(0)
        } else {
            Phase::Before
        };
        Self {
            spec: Arc::new(spec),
            phase,
            recent: Vec::new(),
        }
    }

    fn forced_token(&self) -> Option<TokenId> {
        match self.phase {
            Phase::Closing(index) => Some(self.spec.end[index]),
            _ => None,
        }
    }

    fn accept(&mut self, token: TokenId) -> Result<(), String> {
        let window = self.spec.start.len().max(self.spec.end.len());
        self.recent.push(token);
        if self.recent.len() > window {
            self.recent.remove(0);
        }
        self.phase = match self.phase {
            Phase::Before if self.recent.ends_with(&self.spec.start) => {
                self.recent.clear();
                Phase::Reasoning(0)
            }
            Phase::Before => Phase::Before,
            Phase::Reasoning(_) if self.recent.ends_with(&self.spec.end) => Phase::After,
            Phase::Reasoning(count) => {
                let count = count + 1;
                if count >= self.spec.tokens {
                    // A partially emitted end tag is completed, not restarted.
                    let started = (1..self.spec.end.len())
                        .rev()
                        .find(|length| self.recent.ends_with(&self.spec.end[..*length]))
                        .unwrap_or(0);
                    Phase::Closing(started)
                } else {
                    Phase::Reasoning(count)
                }
            }
            Phase::Closing(index) => {
                if token != self.spec.end[index] {
                    return Err("token violates forced reasoning closure".into());
                }
                if index + 1 == self.spec.end.len() {
                    Phase::After
                } else {
                    Phase::Closing(index + 1)
                }
            }
            Phase::After => Phase::After,
        };
        Ok(())
    }

    /// Tokens of an inner forced run that the budget still admits unchanged.
    fn admits(&self, tokens: &[TokenId]) -> usize {
        let mut preview = self.clone();
        for (index, token) in tokens.iter().enumerate() {
            if preview.forced_token().is_some() || preview.accept(*token).is_err() {
                return index;
            }
        }
        tokens.len()
    }
}

/// The request's grammar (if any) composed with its generation controls.
pub(crate) struct Controlled {
    inner: Option<Box<dyn Constraint>>,
    suppressed: Option<Arc<BTreeSet<TokenId>>>,
    /// All-ones mask over `0..vocabulary` with `suppressed` bits cleared,
    /// shared across forks/stages so unconstrained rows avoid reallocation.
    suppressed_base: Option<Arc<[u32]>>,
    budget: Option<Budget>,
    vocabulary: usize,
    position: usize,
}

fn is_unconstrained(mask: &[u32], vocabulary: usize) -> bool {
    let full_words = vocabulary / 32;
    let rem = vocabulary % 32;
    mask.len() == vocabulary.div_ceil(32)
        && mask[..full_words].iter().all(|&word| word == u32::MAX)
        && (rem == 0 || {
            let tail = (1u32 << rem) - 1;
            (mask[full_words] & tail) == tail
        })
}

fn full_vocabulary_mask(vocabulary: usize) -> Vec<u32> {
    let mut mask = vec![u32::MAX; vocabulary.div_ceil(32)];
    if vocabulary % 32 != 0 {
        *mask.last_mut().unwrap() = (1u32 << (vocabulary % 32)) - 1;
    }
    mask
}

impl Controlled {
    /// `None` when no control restricts selection, leaving the grammar as is.
    pub(crate) fn compose(
        inner: Option<Box<dyn Constraint>>,
        end_of_generation: EndOfGeneration,
        stop_tokens: &BTreeSet<TokenId>,
        never: &BTreeSet<TokenId>,
        budget: Option<&ReasoningBudget>,
        vocabulary: usize,
    ) -> Result<Option<Box<dyn Constraint>>, String> {
        // The tokens selection excludes: the model's never-selected tokens,
        // plus its stop tokens when end of generation is suppressed.
        let suppressed: BTreeSet<TokenId> = match end_of_generation {
            EndOfGeneration::Suppress => never.union(stop_tokens).copied().collect(),
            EndOfGeneration::Stop => never.clone(),
        };
        if suppressed.is_empty() && budget.is_none() {
            return Ok(inner);
        }
        if let Some(budget) = budget {
            budget.validate(vocabulary)?;
            if budget.end.iter().any(|token| suppressed.contains(token)) {
                return Err("reasoning end tag cannot use a suppressed token".into());
            }
        }
        let suppressed_base = (!suppressed.is_empty())
            .then(|| {
                let mut mask = full_vocabulary_mask(vocabulary);
                for token in &suppressed {
                    if let Some(word) = mask.get_mut(token.0 as usize / 32) {
                        *word &= !(1 << (token.0 % 32));
                    }
                }
                (!is_unconstrained(&mask, vocabulary)).then(|| Arc::from(mask))
            })
            .flatten();
        let position = inner.as_ref().map_or(0, |inner| inner.position());
        Ok(Some(Box::new(Self {
            inner,
            suppressed: (!suppressed.is_empty()).then(|| Arc::new(suppressed)),
            suppressed_base,
            budget: budget.cloned().map(Budget::new),
            vocabulary,
            position,
        })))
    }

    fn apply_suppressed(&self, inner_mask: Option<Arc<[u32]>>) -> Option<Arc<[u32]>> {
        let Some(suppressed) = &self.suppressed else {
            return inner_mask;
        };
        let Some(inner) = inner_mask else {
            return self.suppressed_base.clone();
        };
        let needs_clear = suppressed.iter().any(|token| {
            inner
                .get(token.0 as usize / 32)
                .is_some_and(|word| word & (1 << (token.0 % 32)) != 0)
        });
        if !needs_clear {
            return Some(inner);
        }
        let mut mask = inner.to_vec();
        for token in suppressed.iter() {
            if let Some(word) = mask.get_mut(token.0 as usize / 32) {
                *word &= !(1 << (token.0 % 32));
            }
        }
        Some(mask.into())
    }
}

fn single(vocabulary: usize, token: TokenId) -> Arc<[u32]> {
    let mut mask = vec![0u32; vocabulary.div_ceil(32)];
    mask[token.0 as usize / 32] |= 1 << (token.0 % 32);
    mask.into()
}

impl Constraint for Controlled {
    fn position(&self) -> usize {
        self.position
    }

    fn fork(&self) -> Box<dyn Constraint> {
        Box::new(Self {
            inner: self.inner.as_ref().map(|inner| inner.fork()),
            suppressed: self.suppressed.clone(),
            suppressed_base: self.suppressed_base.clone(),
            budget: self.budget.clone(),
            vocabulary: self.vocabulary,
            position: self.position,
        })
    }

    fn stage(&self, tokens: &[TokenId]) -> Result<Box<dyn Constraint>, String> {
        if let Some(suppressed) = &self.suppressed {
            if tokens.iter().any(|token| suppressed.contains(token)) {
                return Err("suppressed token was selected".into());
            }
        }
        let mut budget = self.budget.clone();
        if let Some(budget) = budget.as_mut() {
            for token in tokens {
                budget.accept(*token)?;
            }
        }
        let inner = self
            .inner
            .as_ref()
            .map(|inner| inner.stage(tokens))
            .transpose()?;
        Ok(Box::new(Self {
            inner,
            suppressed: self.suppressed.clone(),
            suppressed_base: self.suppressed_base.clone(),
            budget,
            vocabulary: self.vocabulary,
            position: self.position + tokens.len(),
        }))
    }

    fn forced(&self, limit: usize) -> Result<Vec<TokenId>, String> {
        if limit == 0 {
            return Err("forced-token allowance must be positive".into());
        }
        if let Some(budget) = &self.budget {
            if let Phase::Closing(index) = budget.phase {
                let closing = &budget.spec.end[index..];
                let count = closing.len().min(limit);
                let Some(inner) = &self.inner else {
                    return Ok(closing[..count].to_vec());
                };
                let mut admitted = Vec::with_capacity(count);
                let mut current: Option<Box<dyn Constraint>> = None;
                for &token in &closing[..count] {
                    let state = current.as_deref().unwrap_or(inner.as_ref());
                    match state.stage(&[token]) {
                        Ok(next) => {
                            admitted.push(token);
                            current = Some(next);
                        }
                        Err(_) => break,
                    }
                }
                return Ok(admitted);
            }
        }
        let Some(inner) = &self.inner else {
            return Ok(Vec::new());
        };
        let mut forced = inner.forced(limit)?;
        if let Some(suppressed) = &self.suppressed {
            if let Some(end) = forced.iter().position(|token| suppressed.contains(token)) {
                forced.truncate(end);
            }
        }
        if let Some(budget) = &self.budget {
            forced.truncate(budget.admits(&forced));
        }
        Ok(forced)
    }

    fn mask(&self) -> Result<Arc<[u32]>, String> {
        if let Some(token) = self.budget.as_ref().and_then(Budget::forced_token) {
            if let Some(inner) = &self.inner {
                let inner_mask = inner.mask()?;
                let word = token.0 as usize / 32;
                let bit = 1u32 << (token.0 % 32);
                if inner_mask.get(word).is_none_or(|bits| *bits & bit == 0) {
                    return Ok(vec![0u32; self.vocabulary.div_ceil(32)].into());
                }
            }
            return Ok(single(self.vocabulary, token));
        }
        let Some(inner) = &self.inner else {
            return Ok(self
                .suppressed_base
                .clone()
                .unwrap_or_else(|| full_vocabulary_mask(self.vocabulary).into()));
        };
        let mut mask = inner.mask()?.to_vec();
        if let Some(suppressed) = &self.suppressed {
            for token in suppressed.iter() {
                if let Some(word) = mask.get_mut(token.0 as usize / 32) {
                    *word &= !(1 << (token.0 % 32));
                }
            }
        }
        Ok(mask.into())
    }

    fn preview_masks(&self, proposal: &[TokenId]) -> Result<Vec<Option<Arc<[u32]>>>, String> {
        let Some(inner) = &self.inner else {
            let mut masks = Vec::with_capacity(proposal.len() + 1);
            let mut budget = self.budget.clone();
            for row in 0..=proposal.len() {
                let row_mask = match budget.as_ref().and_then(Budget::forced_token) {
                    Some(token) => Some(single(self.vocabulary, token)),
                    None => self.suppressed_base.clone(),
                };
                masks.push(row_mask);
                if row < proposal.len() {
                    let token = proposal[row];
                    let rejected = self
                        .suppressed
                        .as_ref()
                        .is_some_and(|suppressed| suppressed.contains(&token))
                        || budget
                            .as_mut()
                            .is_some_and(|budget| budget.accept(token).is_err());
                    if rejected {
                        let frozen = masks.last().cloned().unwrap();
                        masks.resize(proposal.len() + 1, frozen);
                        break;
                    }
                }
            }
            return Ok(masks);
        };

        // Determine the longest outer-valid prefix and whether the reasoning
        // budget enters `Phase::Closing` anywhere along it. Outside `Closing`,
        // the budget never restricts tokens or alters masks, so delegating
        // directly to `inner.preview_masks` is bit-exact and zero-clone.
        let mut valid_outer = 0;
        let mut uses_closing = self
            .budget
            .as_ref()
            .and_then(Budget::forced_token)
            .is_some();
        let mut budget_preview = self.budget.clone();
        for &token in proposal {
            if self
                .suppressed
                .as_ref()
                .is_some_and(|suppressed| suppressed.contains(&token))
            {
                break;
            }
            if let Some(budget) = budget_preview.as_mut() {
                if budget.accept(token).is_err() {
                    break;
                }
                if budget.forced_token().is_some() {
                    uses_closing = true;
                }
            }
            valid_outer += 1;
        }

        if uses_closing {
            // Budget is in or enters `Phase::Closing` alongside an inner
            // constraint: run the exact `fork` + `stage` preview so budget
            // transitions freeze at the exact point `inner` rejects, and
            // closing tokens intersect with `inner`'s mask.
            let mut masks = Vec::with_capacity(proposal.len() + 1);
            if proposal.is_empty() {
                let mask = self.mask()?;
                masks.push((!is_unconstrained(&mask, self.vocabulary)).then_some(mask));
                return Ok(masks);
            }
            let mut preview = self.fork();
            let mut poisoned = false;
            for row in 0..=proposal.len() {
                let mask = preview.mask()?;
                masks.push((!is_unconstrained(&mask, self.vocabulary)).then_some(mask));
                if row < proposal.len() && !poisoned {
                    match preview.stage(&proposal[row..row + 1]) {
                        Ok(next) if next.position() == preview.position() + 1 => preview = next,
                        Ok(_) => {
                            return Err("constraint preview advanced to an invalid position".into());
                        }
                        Err(_) => poisoned = true,
                    }
                }
            }
            return Ok(masks);
        }

        let inner_masks = inner.preview_masks(&proposal[..valid_outer])?;
        if inner_masks.len() != valid_outer + 1 {
            return Err("constraint preview returned the wrong number of masks".into());
        }
        let mut masks = Vec::with_capacity(proposal.len() + 1);
        let mut last_pair: Option<(Option<Arc<[u32]>>, Option<Arc<[u32]>>)> = None;
        for inner_mask in inner_masks {
            let applied = match &last_pair {
                Some((prev_in, prev_out))
                    if match (prev_in, &inner_mask) {
                        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                        (None, None) => true,
                        _ => false,
                    } =>
                {
                    prev_out.clone()
                }
                _ => {
                    let out = self.apply_suppressed(inner_mask.clone());
                    last_pair = Some((inner_mask, out.clone()));
                    out
                }
            };
            masks.push(applied);
        }
        if masks.len() < proposal.len() + 1 {
            let frozen = masks.last().cloned().unwrap();
            masks.resize(proposal.len() + 1, frozen);
        }
        Ok(masks)
    }
}
