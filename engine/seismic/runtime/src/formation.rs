//! The program former: the one path from rendered source to an executable
//! program on an opened device.
//!
//! Callers render [`ProgramSource`]s; the former keys each by its toolchain
//! and text and serves each requested entry from a compile of that text
//! already live on the device. Entries no live compile holds are compiled
//! together, in one call of the toolchain and never with the entries that
//! are held: a call has a cost of its own and one for each entry it forms,
//! so what is held is not formed again and what is missing shares a call.
//! Variants of a templated kernel share one text, so a text's entries come
//! from as many compiles as the calls that asked for them.
//!
//! A compile lives while a caller holds it. What a caller holds of a formed
//! source is only the compiles its entries are in ([`Formed::entry`]).
//!
//! The former is its toolchain's one caller outside tests for the programs
//! a process serves ([`Toolchain`]). The store keeps each compile's artifact under
//! the text and the entry list compiled, and names the artifact that holds
//! each entry: a later request in any process is loaded from the artifacts
//! that hold its entries, whichever calls formed them. Only what no
//! artifact holds is compiled, once, and stored. Loading compiles nothing.
//! A compile's program is used at once; its artifact is made and stored
//! on the store's thread, off the path that formed it, and any former of
//! the store that wants it meanwhile waits for it and loads it.
//!
//! The store is a cache and may drop any key: an entry no pointer names,
//! or whose named artifact is gone, is classed as compiled and compiled
//! again. Each pointer names its artifact's digest, which a load checks
//! before any toolchain sees the bytes ([`Pointer`]), and bytes were
//! written here under a key that covers their encoding
//! ([`Artifact::ENCODING`]): a pointer that does not parse, an artifact
//! that does not match its digest, or one that does not decode is damaged.
//! Each is reported, missed, and rewritten by the compile it causes. A
//! toolchain may decline an artifact whole and undamaged
//! ([`Declined`](seismic_native_target::Declined)):
//! its platform would have to compile to load it (Vulkan's pipeline cache
//! is a hint a driver may decline, Metal's archive one its OS may), its
//! driver refuses it (a CUBIN after a driver change), or it lacks an entry
//! asked of it. A declined load is a miss too, counted and reported with
//! its reason, and its entries are compiled with the rest and stored again;
//! no load fails a formation.

use crate::artifacts::{ArtifactKey, ArtifactStore, Claim, ProgramStore, Stores};
use crate::native::Linear;
use seismic_native_target::workers::Workers;
use seismic_native_target::{
    Artifact, Compile, Formed, NativeCompilationError, ProgramEntry, ProgramSource, Programs, Toolchain,
};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

/// The programs a device's toolchain has formed (compiled, or loaded from
/// its artifact store) and the seconds its calls took, summed over the
/// threads that formed them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FormedPrograms {
    pub programs: usize,
    pub seconds: f64,
    /// Of them, the ones the toolchain compiled: nothing live held them
    /// and no stored artifact served them.
    pub compiles: u64,
    /// The stored artifacts that did not load: damaged bytes, or ones the
    /// toolchain's platform would not serve without compiling. Their
    /// entries were compiled again, and are counted in `compiles`.
    pub load_misses: u64,
}

/// What several toolchains of one device formed, together.
impl std::iter::Sum for FormedPrograms {
    fn sum<I: Iterator<Item = Self>>(formed: I) -> Self {
        formed.fold(Self::default(), |sum, formed| Self {
            programs: sum.programs + formed.programs,
            seconds: sum.seconds + formed.seconds,
            compiles: sum.compiles + formed.compiles,
            load_misses: sum.load_misses + formed.load_misses,
        })
    }
}

/// What forming a program does, known before it is formed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum FormationClass {
    /// No compiler of the toolchain's runs: compiles live on the device
    /// hold every requested entry, or the store keeps an artifact that
    /// serves those they lack, unless the platform declines to load it
    /// without compiling ([`FormedPrograms::load_misses`]).
    Kept,
    /// The toolchain compiles the entries no live compile holds.
    Compiled,
}

/// `call` on a thread of the former's ([`seismic_threads::run`]) while the
/// caller waits. A call hands its program to the platform's compiler (NVRTC,
/// or a Vulkan or Metal driver's shader compiler), whose recursion depth
/// follows the program and the driver, neither of which the caller chose,
/// so no toolchain call runs on its caller's stack, whoever started that
/// thread. A thread is started for each call, which costs microseconds
/// beside a compile or a platform load, and the callers that wait bound how
/// many run at once.
fn on_compiler_stack<R: Send>(call: impl FnOnce() -> R + Send) -> R {
    seismic_threads::run(COMPILER_THREAD, call)
}

/// The name of every thread a toolchain call runs on.
const COMPILER_THREAD: &str = "seismic-compile";

pub(crate) struct ProgramFormer<T: Toolchain> {
    /// Shared with the stores its compiles leave ([`ProgramFormer::compile_stored`]).
    toolchain: Arc<T>,
    store: Arc<ProgramStore>,
    /// Compiles live on the device, by the key of their text. Weak: a
    /// compile lives as long as some caller holds it.
    live: Mutex<HashMap<ArtifactKey, Vec<Weak<Compile<T::Program>>>>>,
    /// Compiles formed by the toolchain (compiled, or loaded from the
    /// store) rather than found live, and the nanoseconds its calls took.
    formed: std::sync::atomic::AtomicUsize,
    forming_nanos: std::sync::atomic::AtomicU64,
    /// What the store was read to keep, by the key of an entry: the
    /// artifact that holds it ([`ProgramFormer::kept`]). A class is read
    /// whenever a price is asked, and these reads would otherwise read the
    /// store each time. A read, held or missed, holds until a store of
    /// that entry ends ([`ProgramStore::stored`]), for other devices of the
    /// store form beside this one, or until a load of what it names misses
    /// ([`ProgramFormer::forget`]).
    stored: Mutex<Stored>,
    /// The stores its compiles began, which it waits for when it drops.
    stores: Arc<Stores>,
    /// The compiles the toolchain ran: entries no live compile held and no
    /// stored artifact served.
    compiles: std::sync::atomic::AtomicU64,
    /// The stored artifacts that did not load ([`FormedPrograms::load_misses`]).
    load_misses: std::sync::atomic::AtomicU64,
    /// What this toolchain's compiles have taken in this process, each with
    /// the entries it formed: what a compile of a source not yet compiled
    /// here is priced by.
    compiled: Mutex<Linear>,
    /// The threads its owner lent for work off the calling thread
    /// ([`ProgramFormer::staff`]); without them every source is formed in
    /// turn on the thread that asks.
    workers: Mutex<Option<Arc<Workers>>>,
}

impl<T: Toolchain> Drop for ProgramFormer<T> {
    /// A former's stores end with it, and no other's: a later process loads
    /// every program it compiled.
    fn drop(&mut self) {
        self.stores.settle();
    }
}

/// What a former read the store to keep ([`ProgramFormer::stored`]), by the
/// key of an entry ([`ProgramFormer::entry_key`]), with the stores of that
/// entry ended when it was read ([`ProgramStore::stored`]).
type Stored = HashMap<ArtifactKey, (Option<Pointer>, u64)>;

/// What an entry's stored pointer names: the artifact that holds the entry,
/// and the digest of that artifact's bytes as they were stored. A load
/// checks the bytes against it before any toolchain sees them, for every
/// backend: a driver may take damaged bytes as code.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Pointer {
    artifact: ArtifactKey,
    digest: ArtifactKey,
}

impl Pointer {
    /// The pointer to the artifact `bytes` of a compile of the text keyed
    /// `key` with the entry list `list`. The artifact's key names its bytes
    /// too, so every compile is stored as a file of its own that no other
    /// compile writes: processes compiling the same entries at once each
    /// write their own artifact and then their pointers, and whichever
    /// pointer is read names a whole artifact its digest matches.
    fn of(key: &ArtifactKey, list: &str, bytes: &[u8]) -> Self {
        let digest = ArtifactKey::of(&[bytes]);
        let artifact = ArtifactKey::of(&[
            b"artifact",
            key.as_str().as_bytes(),
            list.as_bytes(),
            digest.as_str().as_bytes(),
        ]);
        Self { artifact, digest }
    }

    /// The pointer as stored: the artifact's key and its digest.
    fn text(&self) -> String {
        format!("{} {}", self.artifact.as_str(), self.digest.as_str())
    }

    /// The pointer [`Pointer::text`] wrote; none for any other text.
    fn parse(text: &str) -> Option<Self> {
        let (artifact, digest) = text.split_once(' ')?;
        Some(Self { artifact: ArtifactKey::parse(artifact)?, digest: ArtifactKey::parse(digest)? })
    }

    /// Whether `bytes` are the artifact's bytes as they were stored.
    fn holds(&self, bytes: &[u8]) -> bool {
        ArtifactKey::of(&[bytes]) == self.digest
    }
}

/// A source as the former reads it: with the key of its text. Keying
/// hashes the whole text, and a source tuning prices is asked about again
/// at every price, so it is keyed once
/// ([`ProgramFormer::keyed`]); a hash of every rendered source at every
/// price took 0.17 s of each of the allocator's passes (a GB10 load,
/// 2026-10-12).
#[derive(Clone)]
pub(crate) struct Keyed {
    source: ProgramSource,
    key: ArtifactKey,
}

/// Threshold above which a single stored-artifact load, compile, or in-flight
/// wait emits a diagnostic warning naming the affected entries so program
/// preparation never goes silently dark on a slow driver call.
const SLOW_FORMATION: std::time::Duration = std::time::Duration::from_secs(10);

fn entry_symbols(entries: &[ProgramEntry]) -> String {
    entries
        .iter()
        .map(|entry| entry.symbol.as_str())
        .collect::<Vec<_>>()
        .join(", ")
}

/// One line naming an entry list: its entries, tab-separated, each with
/// its group size and constants.
fn listed(entries: &[ProgramEntry]) -> String {
    entries
        .iter()
        .map(|entry| format!("{}|{:?}|{:?}", entry.symbol, entry.group_size, entry.constants))
        .collect::<Vec<_>>()
        .join("\t")
}

impl<T: Toolchain> ProgramFormer<T> {
    pub(crate) fn new(toolchain: T, store: Arc<ProgramStore>) -> Self {
        Self {
            toolchain: Arc::new(toolchain),
            store,
            live: Mutex::new(HashMap::new()),
            formed: std::sync::atomic::AtomicUsize::new(0),
            forming_nanos: std::sync::atomic::AtomicU64::new(0),
            stored: Mutex::default(),
            stores: Arc::default(),
            compiles: std::sync::atomic::AtomicU64::new(0),
            load_misses: std::sync::atomic::AtomicU64::new(0),
            compiled: Mutex::new(Linear::default()),
            workers: Mutex::new(None),
        }
    }

    /// Lend the former `workers` for what it forms off the calling thread,
    /// or take them back (none). Whoever owns a span of formation owns its
    /// concurrency: the former forms on no thread of its own beyond the one
    /// each toolchain call runs on while its caller waits
    /// ([`on_compiler_stack`]). Only storing a compile's artifact runs
    /// apart, on the store's one thread, so no formation waits for it.
    pub(crate) fn staff(&self, workers: Option<Arc<Workers>>) {
        *self.workers.lock().expect("worker slot lock is never poisoned") = workers;
    }

    /// Drop cached program-store lookup entries once load-time formation ends.
    /// Any later lookup transparently reads the store again.
    pub(crate) fn clear_stored(&self) {
        let old = {
            let mut stored = self.stored.lock().expect("stored map lock is never poisoned");
            std::mem::take(&mut *stored)
        };
        drop(old);
    }

    /// Reset accumulated toolchain compile-time observations so optional tuning
    /// search prices its challenger compiles from optional search itself rather
    /// than parallel-contended mandatory canonical formation (`census`).
    pub(crate) fn clear_compiled(&self) {
        *self.compiled.lock().expect("compile observation lock is never poisoned") = Linear::default();
    }

    /// The threads lent to the former, if any.
    pub(crate) fn workers(&self) -> Option<Arc<Workers>> {
        self.workers
            .lock()
            .expect("worker slot lock is never poisoned")
            .clone()
    }

    /// What this toolchain's compiles have taken, by the entries formed.
    pub(crate) fn compiled(&self) -> Linear {
        *self
            .compiled
            .lock()
            .expect("compile observation lock is never poisoned")
    }

    /// The compiles the toolchain has formed for this device, and the time
    /// its calls took.
    pub(crate) fn programs_formed(&self) -> FormedPrograms {
        FormedPrograms {
            programs: self.formed.load(std::sync::atomic::Ordering::Relaxed),
            seconds: std::time::Duration::from_nanos(self.forming_nanos.load(std::sync::atomic::Ordering::Relaxed))
                .as_secs_f64(),
            compiles: self.compiles.load(std::sync::atomic::Ordering::Relaxed),
            load_misses: self.load_misses.load(std::sync::atomic::Ordering::Relaxed),
        }
    }

    pub(crate) fn toolchain(&self) -> &T {
        &self.toolchain
    }

    /// The content address of `source`'s text under this toolchain and the
    /// encoding of its artifacts.
    fn key(&self, source: &ProgramSource) -> ArtifactKey {
        let identity = self.toolchain.identity();
        ArtifactKey::of(&[
            identity.namespace.as_bytes(),
            identity.material.as_bytes(),
            identity.stored.as_bytes(),
            &T::Artifact::ENCODING.to_le_bytes(),
            source.text.as_bytes(),
        ])
    }

    /// Where the store keeps which artifact holds `entry` of the text keyed
    /// `key`: each entry is kept apart, so any set of entries a request
    /// names is served from the artifacts that hold them.
    fn entry_key(key: &ArtifactKey, entry: &ProgramEntry) -> ArtifactKey {
        ArtifactKey::of(&[
            b"entry",
            key.as_str().as_bytes(),
            listed(std::slice::from_ref(entry)).as_bytes(),
        ])
    }

    /// The live compiles of the text keyed `key` that hold entries of
    /// `entries`, and the entries none of them holds.
    fn held(
        &self,
        key: &ArtifactKey,
        entries: &[ProgramEntry],
    ) -> (Vec<Arc<Compile<T::Program>>>, Vec<ProgramEntry>) {
        let live = self
            .live
            .lock()
            .expect("live program lock is never poisoned")
            .get(key)
            .map(|compiles| compiles.iter().filter_map(Weak::upgrade).collect::<Vec<_>>())
            .unwrap_or_default();
        let mut holding = Vec::<Arc<Compile<T::Program>>>::new();
        let mut missing = Vec::new();
        for entry in entries {
            if holding.iter().any(|compile| compile.entries().contains(entry)) {
                continue;
            }
            match live.iter().find(|compile| compile.entries().contains(entry)) {
                Some(compile) => holding.push(compile.clone()),
                None if !missing.contains(entry) => missing.push(entry.clone()),
                None => {}
            }
        }
        (holding, missing)
    }

    /// The pointer to the stored artifact that holds `entry` of the text
    /// keyed `key`, if the store keeps one and the artifact it names; a
    /// miss when the store dropped either, or keeps a pointer that does not
    /// parse (damaged), which is reported and which the compile rewrites:
    /// the store is a cache.
    fn kept(&self, key: &ArtifactKey, entry: &ProgramEntry) -> Option<Pointer> {
        let entry_key = Self::entry_key(key, entry);
        let stores = self.store.stored(&entry_key);
        if let Some((kept, read)) = self.stored().get(&entry_key) {
            if *read == stores {
                return kept.clone();
            }
        }
        let store = &*self.store;
        let namespace = self.toolchain.identity().namespace;
        let kept = (|| {
            let named = store.get(namespace, &entry_key)?;
            let Some(kept) = std::str::from_utf8(&named).ok().and_then(Pointer::parse) else {
                let pointer = entry_key.as_str();
                tracing::warn!("artifact store: the stored pointer {namespace}/{pointer} does not parse; it is compiled again");
                return None;
            };
            store.contains(namespace, &kept.artifact).then_some(kept)
        })();
        self.stored().insert(entry_key, (kept.clone(), stores));
        kept
    }

    /// Forget what the store was read to keep of `entries` of the text
    /// keyed `key`: a load of it missed (the artifact gone, damaged or
    /// declined), so the next read finds what the store keeps now.
    fn forget(&self, key: &ArtifactKey, entries: &[ProgramEntry]) {
        let mut stored = self.stored();
        for entry in entries {
            stored.remove(&Self::entry_key(key, entry));
        }
    }

    fn stored(&self) -> std::sync::MutexGuard<'_, Stored> {
        self.stored
            .lock()
            .expect("store reading lock is never poisoned")
    }

    /// `source` as the former reads it ([`Keyed`]).
    pub(crate) fn keyed(&self, source: ProgramSource) -> Keyed {
        Keyed {
            key: self.key(&source),
            source,
        }
    }

    /// What forming `sources` together does: compiled when the toolchain
    /// compiles any of them, and then the most entries one source's
    /// compile forms (the sources compile at once, so the call takes what
    /// its largest compile does). It reads the device's live compiles and
    /// the store and forms nothing.
    pub(crate) fn class(&self, sources: &[Keyed]) -> (FormationClass, usize) {
        let entries = sources
            .iter()
            .map(|source| self.compiling(source))
            .max()
            .unwrap_or(0);
        match entries {
            0 => (FormationClass::Kept, 0),
            entries => (FormationClass::Compiled, entries),
        }
    }

    /// How many entries of `source` the toolchain compiles: those no live
    /// compile holds, no former of the store is forming or storing (forming
    /// them would wait for it and load), and no stored artifact holds. The
    /// flight is read before the store: a store that ends between the two
    /// has counted its end, so the store's read sees what it stored, where
    /// the other order could miss both.
    fn compiling(&self, keyed: &Keyed) -> usize {
        let (_, missing) = self.held(&keyed.key, &keyed.source.entries);
        missing
            .iter()
            .filter(|entry| {
                !self.store.in_flight(&Self::entry_key(&keyed.key, entry)) && self.kept(&keyed.key, entry).is_none()
            })
            .count()
    }

    /// Form every source, at once on the threads lent to the former
    /// ([`ProgramFormer::staff`]) and in turn without them, each toolchain
    /// call on a compiler thread ([`on_compiler_stack`]). Formed sources
    /// are returned in source order.
    pub(crate) fn form(
        &self,
        sources: &[ProgramSource],
    ) -> Result<Vec<Formed<T::Program>>, NativeCompilationError>
    where
        T: Sync,
        T::Program: Send + Sync,
    {
        match self.workers() {
            Some(workers) => workers
                .each(sources, |source| self.form_one(source))
                .into_iter()
                .collect(),
            None => sources.iter().map(|source| self.form_one(source)).collect(),
        }
    }

    /// The one way a program is had on this device. The entries no live
    /// compile holds are loaded from the stored artifacts that hold them;
    /// those none holds are compiled once, together, their artifact stored
    /// with each of its entries named, off the path that formed it, and its
    /// program used. The missing entries are claimed in the store first
    /// ([`ProgramStore::claim`]): what another device or thread is forming
    /// or storing is waited for and loaded.
    fn form_one(
        &self,
        source: &ProgramSource,
    ) -> Result<Formed<T::Program>, NativeCompilationError> {
        let key = self.key(source);
        let (mut compiles, missing) = self.held(&key, &source.entries);
        if missing.is_empty() {
            return Ok(Formed::new(key, compiles));
        }
        let began = std::time::Instant::now();
        let namespace = self.toolchain.identity().namespace;
        let claimed = missing.iter().map(|entry| Self::entry_key(&key, entry)).collect::<Vec<_>>();
        let claim = self.store.claim(&claimed);
        // What a thread of this device formed while the claim waited.
        let (formed_beside, missing) = self.held(&key, &missing);
        compiles.extend(formed_beside);
        if missing.is_empty() {
            return Ok(Formed::new(key, compiles));
        }
        // What another former formed is read once it is stored.
        claim.settled();
        let wait_took = began.elapsed();
        if wait_took >= SLOW_FORMATION {
            tracing::warn!(
                "program formation: waiting for in-flight {namespace} [{}] took {:.2} s",
                entry_symbols(&missing),
                wait_took.as_secs_f64(),
            );
        }
        self.formed
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // The missing entries by the stored artifact that holds them, in
        // the order first asked, and those no artifact holds.
        let mut loads: Vec<(Pointer, Vec<ProgramEntry>)> = Vec::new();
        let mut compiling = Vec::new();
        for entry in missing {
            match self.kept(&key, &entry) {
                Some(kept) => match loads.iter_mut().find(|(group, _)| *group == kept) {
                    Some((_, entries)) => entries.push(entry),
                    None => loads.push((kept, vec![entry])),
                },
                None => compiling.push(entry),
            }
        }
        let mut formed = Vec::new();
        for (kept, entries) in loads {
            // The store dropped the artifact: its entries are compiled
            // with the rest.
            let Some(artifact) = self.artifact(&kept) else {
                self.forget(&key, &entries);
                compiling.extend(entries);
                continue;
            };
            let load_began = std::time::Instant::now();
            let loaded = on_compiler_stack(|| self.toolchain.load(&artifact, &entries));
            let load_took = load_began.elapsed();
            if load_took >= SLOW_FORMATION {
                tracing::warn!(
                    "program formation: loading {namespace} [{}] from stored artifact took {:.2} s",
                    entry_symbols(&entries),
                    load_took.as_secs_f64(),
                );
            }
            match loaded {
                Ok(program) => formed.push(Compile::new(entries, program)),
                // The toolchain declined the artifact: its entries are
                // compiled with the rest, and stored again.
                Err(declined) => {
                    self.load_misses
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let kept = kept.artifact.as_str();
                    tracing::warn!("artifact store: the stored artifact {namespace}/{kept} does not load ({declined}); it is compiled again");
                    self.forget(&key, &entries);
                    compiling.extend(entries);
                }
            }
        }
        if !compiling.is_empty() {
            let program = self.compile_stored(&key, source, &compiling, claim)?;
            formed.push(Compile::new(compiling, program));
        }
        let mut live = self
            .live
            .lock()
            .expect("live program lock is never poisoned");
        live.retain(|_, compiles| {
            compiles.retain(|compile| compile.strong_count() > 0);
            !compiles.is_empty()
        });
        let held = live.entry(key.clone()).or_default();
        for compile in formed {
            let compile = Arc::new(compile);
            held.push(Arc::downgrade(&compile));
            compiles.push(compile);
        }
        drop(live);
        let took = u64::try_from(began.elapsed().as_nanos())
            .expect("a formation's nanoseconds fit 64 bits");
        self.forming_nanos
            .fetch_add(took, std::sync::atomic::Ordering::Relaxed);
        Ok(Formed::new(key, compiles))
    }

    /// The artifact `kept` names, its bytes checked against the pointer's
    /// digest and decoded, opened in place where it opens so and the store
    /// keeps them in a file: bytes and file both read under the store's
    /// hold ([`ArtifactStore::held`]), which the artifact keeps while it
    /// lives, so no eviction removes the file before its platform opens it.
    /// None when the store has dropped it, or keeps bytes that do not match
    /// the digest or do not decode (damaged), which are reported, counted as
    /// a load miss and compiled again: the store is a cache, and the compile
    /// rewrites them.
    fn artifact(&self, kept: &Pointer) -> Option<T::Artifact> {
        let namespace = self.toolchain.identity().namespace;
        let (bytes, held) = match T::Artifact::IN_PLACE.then(|| self.store.held(namespace, &kept.artifact)).flatten() {
            Some((bytes, held)) => (bytes, Some(held)),
            None => (self.store.get(namespace, &kept.artifact)?, None),
        };
        let damage = match kept.holds(&bytes) {
            false => "does not match the digest its pointer names",
            true => match T::Artifact::decode(&bytes, held) {
                Some(artifact) => return Some(artifact),
                None => "does not decode",
            },
        };
        self.load_misses.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let artifact = kept.artifact.as_str();
        tracing::warn!("artifact store: the stored artifact {namespace}/{artifact} {damage}; it is compiled again");
        None
    }

    /// Compile `entries` of `source`'s text and return the program the
    /// compile formed. Its artifact is made and stored, with each entry
    /// named, off this path ([`Claim::store`]): the program is used at once,
    /// and what making the artifact takes (Metal's archive serialization,
    /// ~40 ms a program on an M4 Pro, 2026-11-13) never delays it.
    fn compile_stored(
        &self,
        key: &ArtifactKey,
        source: &ProgramSource,
        entries: &[ProgramEntry],
        claim: Claim,
    ) -> Result<T::Program, NativeCompilationError> {
        let compiling = ProgramSource {
            text: source.text.clone(),
            entries: entries.to_vec(),
        };
        let began = std::time::Instant::now();
        let (pending, program) = on_compiler_stack(|| self.toolchain.compile(&compiling))?;
        let took = began.elapsed();
        let namespace = self.toolchain.identity().namespace;
        if took >= SLOW_FORMATION {
            tracing::warn!(
                "program formation: compiling {namespace} [{}] took {:.2} s",
                entry_symbols(entries),
                took.as_secs_f64(),
            );
        }
        self.compiles
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.compiled
            .lock()
            .expect("compile observation lock is never poisoned")
            .observe(entries.len(), took.as_secs_f64());
        let (key, list) = (key.clone(), listed(entries));
        let entry_keys = entries.iter().map(|entry| Self::entry_key(&key, entry)).collect::<Vec<_>>();
        let (toolchain, store, storing) = (self.toolchain.clone(), self.store.clone(), entry_keys.clone());
        claim.store(&storing, &self.stores, move || match toolchain.artifact(pending) {
            Ok(artifact) => {
                let pointer = Pointer::of(&key, &list, &artifact);
                store.put(namespace, &pointer.artifact, &artifact);
                let text = pointer.text();
                for entry_key in &entry_keys {
                    store.put(namespace, entry_key, text.as_bytes());
                }
            }
            Err(error) => tracing::warn!(
                "artifact store: the artifact of {namespace}/{} ({list}) is not made: {error}; a later process compiles it again",
                key.as_str()
            ),
        });
        Ok(program)
    }
}

impl<T: Toolchain + Sync> Programs<T> for ProgramFormer<T>
where
    T::Program: Send + Sync,
{
    fn form(&self, sources: &[ProgramSource]) -> Result<Vec<Formed<T::Program>>, NativeCompilationError> {
        ProgramFormer::form(self, sources)
    }
}
