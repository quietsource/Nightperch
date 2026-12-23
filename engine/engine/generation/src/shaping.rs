use crate::{Constraint, Sampling, SelectSpec, Shaping, TokenId};
use std::sync::Arc;

pub const HISTORY_WIDTH: usize = 64;

pub fn selection_history(
    accepted: &[TokenId],
    proposal_prefix: &[TokenId],
) -> Result<Arc<[i32]>, String> {
    let mut packed = [-1; HISTORY_WIDTH];
    let keep_proposal = proposal_prefix.len().min(HISTORY_WIDTH);
    let keep_accepted = accepted
        .len()
        .min(HISTORY_WIDTH.saturating_sub(keep_proposal));
    let source = accepted[accepted.len() - keep_accepted..]
        .iter()
        .chain(&proposal_prefix[proposal_prefix.len() - keep_proposal..]);
    let start = HISTORY_WIDTH - keep_accepted - keep_proposal;
    for (destination, token) in packed[start..].iter_mut().zip(source) {
        *destination = i32::try_from(token.0)
            .map_err(|_| "selection history token exceeds the packed i32 domain")?;
    }
    Ok(Arc::from(packed))
}

pub fn verification_selects(
    generated_position: usize,
    accepted: &[TokenId],
    proposal: &[TokenId],
    constraint: Option<&dyn Constraint>,
    sampling: Sampling,
    shaping: Shaping,
    seed: u64,
) -> Result<Vec<SelectSpec>, String> {
    let masks = constraint
        .map(|constraint| constraint.preview_masks(proposal))
        .transpose()?;
    if let Some(masks) = &masks {
        if masks.len() != proposal.len() + 1 {
            return Err("constraint preview returned the wrong number of masks".into());
        }
    }
    let mut selects = Vec::with_capacity(proposal.len() + 1);
    for row in 0..=proposal.len() {
        let mask = masks.as_ref().and_then(|masks| masks[row].clone());
        selects.push(SelectSpec {
            sampling,
            seed,
            position: generated_position
                .checked_add(row)
                .ok_or("selection position exhausted")?,
            domain: 0,
            mask,
            shaping,
            history: shaping
                .uses_history()
                .then(|| selection_history(accepted, &proposal[..row]))
                .transpose()?,
        });
    }
    Ok(selects)
}
