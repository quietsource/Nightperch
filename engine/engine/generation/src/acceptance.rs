use crate::TokenId;
use std::collections::BTreeSet;

/// Number of leading draft tokens confirmed by the target samples. A stop
/// token is never accepted as a draft match; it may only be emitted as the
/// target-sampled bonus token.
pub fn accept_prefix(
    proposal: &[TokenId],
    samples: &[TokenId],
    stops: &BTreeSet<TokenId>,
) -> Result<usize, String> {
    if samples.len() < proposal.len() {
        return Err("verification samples do not cover every proposal token".into());
    }
    Ok(proposal
        .iter()
        .zip(samples)
        .take_while(|(proposed, sampled)| proposed == sampled && !stops.contains(proposed))
        .count())
}
