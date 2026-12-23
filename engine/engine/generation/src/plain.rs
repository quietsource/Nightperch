use crate::method::{
    DevicePriming, Method, MethodCheckpoint, MethodCheckpointError, MethodChoice, MethodEffects,
    MethodRequirements, MethodState, Propose, Verification,
};
use perchcore_executor::{
    Demand, FeatureReader, FeatureRef, Operation, Outcome, RequestId, SelectSpec, TokenId,
};

#[derive(Clone, Copy, Debug, Default)]
pub struct Plain;

impl Method for Plain {
    fn identity(&self) -> &str {
        "plain"
    }

    fn capability(&self) -> MethodChoice {
        MethodChoice::Plain
    }

    fn requires(&self) -> MethodRequirements {
        MethodRequirements {
            prefill_demand: Demand::NONE,
            closing_demand: Demand::NONE,
            verify_demand: Demand::NONE,
            head: false,
        }
    }

    fn embeds_prompt_tokens(&self) -> bool {
        false
    }

    fn proposals(&self) -> usize {
        0
    }

    fn create(
        &self,
        checkpoint: Option<&MethodCheckpoint>,
    ) -> Result<Box<dyn MethodState>, String> {
        match checkpoint {
            None | Some(MethodCheckpoint::Plain) => Ok(Box::new(PlainState)),
            Some(MethodCheckpoint::Mtp(_) | MethodCheckpoint::DFlash(_)) => {
                Err("a drafter checkpoint cannot restore plain state".into())
            }
        }
    }
}

#[derive(Clone)]
struct PlainState;

impl MethodState for PlainState {
    fn fork_transition(&self) -> Box<dyn MethodState> {
        Box::new(self.clone())
    }

    fn device_priming(&self) -> Option<DevicePriming> {
        None
    }

    fn prime(
        &mut self,
        _: RequestId,
        _: &[TokenId],
        _: Option<TokenId>,
        _: Option<FeatureRef>,
        _: usize,
        _: Option<usize>,
        _: &mut dyn FeatureReader,
    ) -> Result<MethodEffects, String> {
        Ok(MethodEffects::default())
    }

    fn propose(&mut self, _: RequestId, _: &[SelectSpec]) -> Propose {
        Propose::empty()
    }

    fn observe(
        &mut self,
        _: RequestId,
        _: Verification<'_>,
        _: &mut dyn FeatureReader,
    ) -> Result<MethodEffects, String> {
        Ok(MethodEffects::default())
    }

    fn reconcile(&mut self, _: &Operation, _: Outcome) -> Result<(), String> {
        Err("plain generation cannot receive method operations".into())
    }

    fn checkpoint(&self) -> Result<MethodCheckpoint, MethodCheckpointError> {
        Ok(MethodCheckpoint::Plain)
    }

    fn evict(&mut self) {}

    fn reclaimable(&self) -> u64 {
        0
    }
}
