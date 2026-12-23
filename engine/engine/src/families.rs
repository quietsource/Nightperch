//! Recognition over the registered model families (integration spec §4.3;
//! the list is `perchcore_family_registry::FAMILIES`). Exactly one family
//! must claim a package's architecture. Whether that family admits the
//! file's feature set is its inspection's decision, which names every
//! feature it refuses.

use crate::error::{UnsupportedModel, UnsupportedReason};
use perchcore_artifacts::gguf::{Directory, Value};
use perchcore_family_contracts::ModelFamily;
use perchcore_family_registry::FAMILIES;

/// The architectures a separate drafter's GGUF may declare: a DFlash-family
/// block drafter, a Gemma 4 assistant, a Qwen4 prediction head, and a
/// NemoChonk MTP head ([`crate::host::bind_draft`] interprets each).
const DRAFTER_ARCHITECTURES: &[&str] = &[
    perchcore_family_dflash::ARCHITECTURE,
    perchcore_family_gemma4::ASSISTANT_ARCHITECTURE,
    perchcore_family_qwen4exp::FAMILY_ID,
    perchcore_family_registry::NEMOCHONK_ARCHITECTURE,
    perchcore_family_registry::MISTRAL5_ARCHITECTURE,
];

/// The `general.architecture` values the engine recognizes, as targets and
/// as separate drafters. Recognition is not admission: a recognized file
/// may still be refused for its feature set. `withheld` are the target
/// architectures whose family is withheld from serving, each with why
/// ([`ModelFamily::withheld`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Architectures {
    pub targets: Vec<&'static str>,
    pub drafters: Vec<&'static str>,
    pub withheld: Vec<(&'static str, &'static str)>,
}

pub fn architectures() -> Architectures {
    Architectures {
        targets: FAMILIES
            .iter()
            .flat_map(|family| family.architectures().iter().copied())
            .collect(),
        drafters: DRAFTER_ARCHITECTURES.to_vec(),
        withheld: FAMILIES
            .iter()
            .filter_map(|family| Some((family.architectures(), family.withheld()?)))
            .flat_map(|(architectures, reason)| {
                architectures
                    .iter()
                    .map(move |architecture| (*architecture, reason))
            })
            .collect(),
    }
}

/// The one family that claims `target`'s architecture.
pub fn recognize(target: &Directory) -> Result<&'static dyn ModelFamily, UnsupportedModel> {
    let Some(architecture) = target
        .value("general.architecture")
        .and_then(Value::string)
        .filter(|architecture| !architecture.is_empty())
    else {
        return Err(UnsupportedModel::unreadable(
            "the header names no architecture",
        ));
    };
    let mut matches = FAMILIES
        .iter()
        .copied()
        .filter(|family| family.recognizes(target));
    match (matches.next(), matches.next()) {
        (Some(family), None) => Ok(family),
        (None, _) => Err(UnsupportedModel::reason(
            UnsupportedReason::Architecture {
                architecture: architecture.to_owned(),
            },
            format!("no registered model family recognizes architecture {architecture:?}"),
        )),
        (Some(first), Some(second)) => Err(UnsupportedModel::reason(
            UnsupportedReason::Architecture {
                architecture: architecture.to_owned(),
            },
            format!(
                "architecture {architecture:?} is claimed by both the {} and {} families",
                first.name(),
                second.name()
            ),
        )),
    }
}
