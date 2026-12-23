//! Tuning pin: a development-only measurement tool, which only the harness
//! installs; a served engine installs none, and with none installed tuning
//! runs as it would without it (one lock a tuned unit, at load).
//!
//! Tuning runs at every load and may choose different configurations between
//! runs, so two runs are bit-comparable only when every entry runs the same
//! configuration. A process that installs [`TuningPin::Record`] tunes each
//! entry (keyed by entry, element bindings and static values) once and reuses
//! that choice for every later load in the process; [`recorded`] returns the
//! choices. A process that installs [`TuningPin::Replay`] with those choices
//! runs exactly them and tunes nothing. A unit without a recorded choice (a
//! shape the recording run never prepared) runs its declared default
//! configuration, untuned, and is reported as not replayed, and so does one
//! whose recorded configuration names parameters this build does not declare
//! ([`TuningEvent::Pinned`](super::TuningEvent::Pinned) with
//! [`PinnedChoice::NotReplayed`]), so its timing is never mistaken for the
//! recorded choice's.
//!
//! A pin that replays or runs defaults tunes nothing: a load under it asks
//! for no search ([`tunes_nothing`]).
//!
//! Only `perchcore-harness` installs a pin (`--tuning-record` /
//! `--tuning-replay` / `--tuning-defaults`). The pin is process-global so
//! that no production API carries it; nothing acts on it unless one was
//! installed.

use super::{PinnedChoice, TuningKey};
use seismic::{NativeSpecialization, OnDevice};
use std::collections::BTreeMap;
use std::sync::Mutex;

/// The configuration chosen for one entry at one set of bindings and static
/// values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PinnedConfiguration {
    pub entry: String,
    pub bindings: String,
    pub statics: BTreeMap<String, u64>,
    pub params: BTreeMap<String, u64>,
    /// Launch-scoped parameters, by launch ordinal and name.
    pub launch_params: BTreeMap<(usize, String), u64>,
}

pub enum TuningPin {
    /// Tune each entry once per process and record the choice, on top of
    /// these configurations, which an earlier load of another shape
    /// recorded.
    Record(Vec<PinnedConfiguration>),
    /// Run exactly these configurations; tune nothing.
    Replay(Vec<PinnedConfiguration>),
    /// Run every entry's declared default configuration; tune nothing.
    Defaults,
}

struct Installed {
    replay: bool,
    defaults: bool,
    configurations: Vec<PinnedConfiguration>,
}

static PIN: Mutex<Option<Installed>> = Mutex::new(None);

impl Installed {
    fn of(pin: TuningPin) -> Self {
        match pin {
            TuningPin::Record(configurations) => Self {
                replay: false,
                defaults: false,
                configurations,
            },
            TuningPin::Replay(configurations) => Self {
                replay: true,
                defaults: false,
                configurations,
            },
            TuningPin::Defaults => Self {
                replay: true,
                defaults: true,
                configurations: Vec::new(),
            },
        }
    }
}

/// Install the pin for every later program preparation in this process.
pub fn install(pin: TuningPin) {
    *PIN.lock().expect("tuning pin lock poisoned") = Some(Installed::of(pin));
}

/// The configurations recorded (or replayed) so far.
pub fn recorded() -> Vec<PinnedConfiguration> {
    PIN.lock()
        .expect("tuning pin lock poisoned")
        .as_ref()
        .map_or_else(Vec::new, |installed| installed.configurations.clone())
}

/// Whether the installed pin runs what it holds and tunes nothing: a load
/// under it has no use for a search.
pub fn tunes_nothing() -> bool {
    PIN.lock()
        .expect("tuning pin lock poisoned")
        .as_ref()
        .is_some_and(|installed| installed.replay)
}

/// What the pin decides for one tuning key.
pub(super) enum Pinned {
    /// No pin is installed, or recording has not seen the key: tune.
    Tune,
    /// Run this configuration, untuned, chosen as the pin says.
    Chosen(NativeSpecialization, PinnedChoice),
}

pub(super) fn lookup(
    key: &TuningKey,
    implementation: &OnDevice,
) -> Result<Pinned, String> {
    let guard = PIN.lock().expect("tuning pin lock poisoned");
    let Some(installed) = guard.as_ref() else {
        return Ok(Pinned::Tune);
    };
    decide(installed, key, implementation)
}

/// What `installed` decides for one tuning key.
fn decide(
    installed: &Installed,
    key: &TuningKey,
    implementation: &OnDevice,
) -> Result<Pinned, String> {
    let (entry, bindings, fixed) = key;
    // The unit's statics and the parameters its call site fixes, which
    // every choice keeps (a dependant's arithmetic, `Tuner::following`).
    let at = fixed.specialization();
    if installed.defaults {
        return implementation
            .default_specialization(&at)
            .map(|chosen| Pinned::Chosen(chosen, PinnedChoice::Defaults))
            .map_err(|error| format!("default configuration of {entry}: {error:?}"));
    }
    let Some(pinned) = installed.configurations.iter().find(|pinned| {
        pinned.entry == *entry && pinned.bindings == *bindings && pinned.statics == fixed.statics
    }) else {
        if !installed.replay {
            return Ok(Pinned::Tune);
        }
        // A unit the recording run never prepared (a shape first seen in this
        // run) runs its declared default, untuned, and is reported as not
        // replayed: a replay never tunes.
        return implementation
            .default_specialization(&at)
            .map(|chosen| Pinned::Chosen(chosen, PinnedChoice::NotReplayed))
            .map_err(|error| format!("default configuration of {entry}: {error:?}"));
    };
    // A parameter the pin does not name (one the implementation gained after
    // the pin was recorded) takes its value in the default configuration at
    // these values, so another build's configurations replay unchanged; one
    // the call site fixes keeps its fixed value. A value applies wherever
    // this build declares its parameter: one recorded on the native, on
    // every launch that declares it, and one recorded on launches, on the
    // native, so a parameter moved between the native and its launches
    // replays its recorded value.
    let defaults = implementation
        .default_specialization(&at)
        .map_err(|error| format!("default configuration of {entry}: {error}"))?;
    let declared = |name: &String| {
        implementation
            .params
            .iter()
            .any(|parameter| &parameter.name == name)
    };
    let declared_in = |launch: usize, name: &String| {
        implementation
            .launches
            .get(launch)
            .is_some_and(|declaration| {
                declaration
                    .params
                    .iter()
                    .any(|parameter| &parameter.name == name)
            })
    };
    let declared_on_launches = |name: &String| {
        (0..implementation.launches.len()).any(|launch| declared_in(launch, name))
    };
    // The one value the pin's launches recorded for `name`, if they agree.
    let on_launches = |name: &str| {
        let mut values = pinned
            .launch_params
            .iter()
            .filter(|((_, recorded), _)| recorded == name)
            .map(|(_, &value)| value);
        let first = values.next()?;
        values.all(|value| value == first).then_some(first)
    };
    // A configuration of another build's parameters (one the pin names that
    // this implementation declares nowhere, a launch's this one declares on
    // other launches only, or launches' values that disagree where this one
    // takes one) is a unit the recording never prepared: it runs its
    // default, reported as not replayed.
    let foreign = pinned
        .params
        .keys()
        .any(|name| !declared(name) && !declared_on_launches(name))
        || pinned.launch_params.keys().any(|(launch, name)| {
            !declared_in(*launch, name) && !(declared(name) && on_launches(name).is_some())
        });
    if foreign {
        return Ok(Pinned::Chosen(defaults, PinnedChoice::NotReplayed));
    }
    let mut specialization = fixed.statics.iter().fold(NativeSpecialization::new(), |spec, (name, value)| {
        spec.with_static(name.clone(), *value)
    });
    for parameter in &implementation.params {
        let value = fixed
            .params
            .get(&parameter.name)
            .or_else(|| pinned.params.get(&parameter.name))
            .copied()
            .or_else(|| on_launches(&parameter.name))
            .or_else(|| defaults.param(&parameter.name))
            .expect("the default configuration values every parameter");
        specialization = specialization.with_param(parameter.name.clone(), value);
    }
    for (launch, declaration) in implementation.launches.iter().enumerate() {
        for parameter in &declaration.params {
            let value = pinned
                .launch_params
                .get(&(launch, parameter.name.clone()))
                .or_else(|| pinned.params.get(&parameter.name))
                .copied()
                .or_else(|| defaults.launch_param(launch, &parameter.name))
                .expect("the default configuration values every launch parameter");
            specialization =
                specialization.with_launch_param(launch, parameter.name.clone(), value);
        }
    }
    implementation
        .validate(&specialization)
        .map_err(|error| format!("pinned configuration {:?}: {error}", pinned.params))?;
    Ok(Pinned::Chosen(specialization, PinnedChoice::Replayed))
}

/// Record a tuned choice when recording.
pub(super) fn record(key: &TuningKey, chosen: &NativeSpecialization) {
    let mut guard = PIN.lock().expect("tuning pin lock poisoned");
    let Some(installed) = guard.as_mut().filter(|installed| !installed.replay) else {
        return;
    };
    let (entry, bindings, fixed) = key;
    installed.configurations.push(PinnedConfiguration {
        entry: (*entry).to_owned(),
        bindings: bindings.clone(),
        statics: fixed.statics.clone(),
        params: chosen.params().clone(),
        launch_params: chosen.launch_params().clone(),
    });
}
