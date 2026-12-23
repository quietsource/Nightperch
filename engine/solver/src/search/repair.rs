//! Search a restriction of an immutable model; all proof status stays local.
use super::{engine, Limits, Options, Stats};
use crate::{Domain, Error, FeasibleSolution, Model, Result};
use std::sync::Arc;

pub(super) struct Repair {
    search: engine::Search,
    pub unrestricted: bool,
}

impl Repair {
    pub fn with_knowledge(
        model: Arc<Model>,
        options: Options,
        domains: Vec<Domain>,
        preferred: Vec<i64>,
        seed: Option<&FeasibleSolution>,
        knowledge: super::knowledge::SharedKnowledge,
    ) -> Result<Self> {
        if domains.len() != model.variables().len() || preferred.len() != domains.len() {
            return Err(Error::InvalidModel("repair context has wrong arity".into()));
        }
        let mut unrestricted = true;
        for (domain, variable) in domains.iter().zip(model.variables()) {
            domain.validate()?;
            if domain.intersect(&variable.domain)? != *domain {
                return Err(Error::InvalidModel(
                    "repair expands an original domain".into(),
                ));
            }
            unrestricted &= *domain == variable.domain;
        }
        let incumbent = if let Some(seed) = seed {
            if !Arc::ptr_eq(&model, &seed.model) {
                return Err(Error::InvalidModel(
                    "repair seed belongs to another model".into(),
                ));
            }
            if seed
                .values()
                .iter()
                .zip(&domains)
                .all(|(v, d)| d.contains(*v))
            {
                let checked = model.validate_assignment(seed.values())?;
                if checked.infeasible || checked.exact_cost != Some(seed.cost()) {
                    return Err(Error::Invariant("invalid repair seed".into()));
                }
                Some(seed.clone())
            } else {
                None
            }
        } else {
            None
        };
        Ok(Self {
            search: engine::Search::with_knowledge(
                model,
                options,
                domains,
                Some(preferred),
                incumbent,
                knowledge,
            )?,
            unrestricted,
        })
    }
    pub fn advance(&mut self, limits: Limits) -> Result<engine::Outcome> {
        self.search.advance_to_witness(limits)
    }
    pub fn update_memory(&mut self) {
        self.search.update_memory();
    }
    pub fn stats(&self) -> &Stats {
        self.search.stats()
    }
    pub fn advance_peak_retained_bytes(&self) -> usize {
        self.search.advance_peak_retained_bytes()
    }
}
