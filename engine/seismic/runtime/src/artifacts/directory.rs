//! A store kept in files under one directory, which every process that
//! opens it on the same directory shares: the user's program store
//! ([`super::ProgramStore::user`], laid out by [`programs`]), and the
//! engine's kernel cache of tuning records, laid out by its own.
//!
//! Its files are a [`seismic_io::Store`], which owns how they are
//! published, locked, read and evicted; a directory store is what Seismic
//! keeps there: the programs, as an [`ArtifactStore`], and when the store
//! evicts. Layout under the root:
//!
//! ```text
//! artifacts/<namespace>/<key>   what a device's program former stores
//!                               ([`ArtifactStore`]): each compile's artifact
//!                               and each entry's pointer, one namespace per
//!                               toolchain; `artifacts/probes` holds the
//!                               devices' probe answers
//! <directory>/<name>            an embedder's own records ([`DirectoryStore::writing`])
//! ```
//!
//! beside the files the store itself keeps ([`seismic_io::store`]).
//!
//! An embedder's records are reached only through the store's lock: held
//! shared to read them ([`DirectoryStore::reading`]), exclusively to write
//! or remove them ([`DirectoryStore::writing`]), in this process or another.
//! The artifacts take no lock to be read or written: each is a content
//! address, never written again, and every reader checks the one it reads
//! whole. One a platform opens by path is held ([`ArtifactStore::held`]):
//! eviction leaves a held file at its path while the hold lives, so the
//! platform finds it there for as long as it reads it.
//!
//! Opening the store, and every quarter of its capacity written after,
//! begins an eviction ([`seismic_io::Store::evict`]) of the least recently
//! used entries beyond its capacity, on a thread of its own, off the path
//! that opened or wrote it. Each artifact is an entry of its own; what the
//! embedder keeps beside them is placed by its layout ([`Eviction`]).
//!
//! Every artifact key is a content address, so an artifact is never
//! invalidated; any artifact that cannot be read is a miss.

use super::{ArtifactKey, ArtifactStore};
use seismic_io::{Durability, Eviction, Examining, Exclusive, Privacy, Shared, Store};
use seismic_native_target::HeldFile;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

/// Bytes a store keeps unless its opener states otherwise.
pub const DEFAULT_CAPACITY: u64 = 1 << 30;

/// The directory under the root that holds the artifacts.
const ARTIFACTS: &str = "artifacts";

/// The layout of a store of programs: each artifact and pointer an entry of
/// its own, and the probe answers (`artifacts/probes`) kept, as forming one
/// again runs its probes.
pub fn programs(path: &Path, _: &Examining<'_>) -> Eviction {
    if path == Path::new(ARTIFACTS).join(crate::probes::NAMESPACE) {
        Eviction::Kept
    } else {
        Eviction::Alone
    }
}

/// A store in files under one directory.
#[derive(Debug)]
pub struct DirectoryStore {
    store: Arc<Store>,
    capacity: u64,
    layout: fn(&Path, &Examining<'_>) -> Eviction,
    /// The eviction under way, if one is.
    eviction: std::sync::Mutex<Option<std::thread::JoinHandle<()>>>,
}

/// The embedder's records of a store, its lock held exclusively
/// ([`seismic_io::Exclusive`], which it derefs to): no reader, other writer
/// or eviction is among them until it is dropped. Dropped, the lock
/// released, it begins an eviction if what the store has written since the
/// last one is a quarter of its capacity.
#[must_use = "the records are held only while this lives"]
#[derive(Debug)]
pub struct Writing<'a> {
    directory: &'a DirectoryStore,
    /// The lock, held until this is dropped.
    held: Option<Exclusive<'a>>,
}

impl<'a> std::ops::Deref for Writing<'a> {
    type Target = Exclusive<'a>;

    fn deref(&self) -> &Exclusive<'a> {
        self.held.as_ref().expect("the lock is held until the records are dropped")
    }
}

impl Drop for Writing<'_> {
    fn drop(&mut self) {
        // Released first: the eviction it begins takes the lock.
        drop(self.held.take());
        self.directory.evict_if_outgrown();
    }
}

impl DirectoryStore {
    /// The store at `root`, created if absent, keeping `capacity` bytes of
    /// entries, the embedder's files placed by `layout`; it begins removing
    /// the least recently used beyond them.
    pub fn open(root: PathBuf, capacity: u64, layout: fn(&Path, &Examining<'_>) -> Eviction) -> std::io::Result<Self> {
        let opened = Store::open(root, Privacy::Shared).map_err(std::io::Error::other)?;
        let store = Self {
            store: Arc::new(opened),
            capacity,
            layout,
            eviction: std::sync::Mutex::new(None),
        };
        store.evict();
        Ok(store)
    }

    pub fn root(&self) -> &Path {
        self.store.root()
    }

    /// The records, read under the store's lock held shared, waiting until
    /// no writer or eviction holds it.
    pub fn reading(&self) -> std::io::Result<Shared<'_>> {
        self.store.shared().map_err(std::io::Error::other)
    }

    /// The records, read, written and removed under the store's lock held
    /// exclusively, waiting until no other holder holds it. A thread holding
    /// the lock takes it again only to wait for itself.
    pub fn writing(&self) -> std::io::Result<Writing<'_>> {
        Ok(Writing { directory: self, held: Some(self.store.exclusive().map_err(std::io::Error::other)?) })
    }

    /// Write `bytes` under `key` of `namespace`, synced, as [`ArtifactStore::put`]
    /// does; whether they were written, which a put only reports.
    pub(crate) fn put_synced(&self, namespace: &str, key: &ArtifactKey, bytes: &[u8]) -> bool {
        self.put_reported(namespace, key, bytes, Durability::Durable)
    }

    /// Publish an artifact, reporting a failure as a warning event, which the
    /// embedder's subscriber carries to its telemetry: a missing artifact
    /// costs its compile again.
    fn put_reported(&self, namespace: &str, key: &ArtifactKey, bytes: &[u8], durability: Durability) -> bool {
        let path = Self::artifact(namespace, key);
        let published = self.store.shared().and_then(|shared| shared.publish(&path, durability, |file| file.write_all(bytes)));
        self.evict_if_outgrown();
        match published {
            Ok(()) => true,
            Err(error) => {
                tracing::warn!("artifact store: cannot write {}: {error}", self.root().join(path).display());
                false
            }
        }
    }

    fn artifact(namespace: &str, key: &ArtifactKey) -> PathBuf {
        Path::new(ARTIFACTS).join(namespace).join(key.as_str())
    }

    /// Begin an eviction if what the store wrote since the last one is a
    /// quarter of its capacity.
    fn evict_if_outgrown(&self) {
        if self.store.written() >= self.capacity / 4 {
            self.evict();
        }
    }

    /// Begin removing the least recently used entries beyond the capacity,
    /// on a thread of its own, unless an eviction is under way. Eviction has
    /// no caller to answer: one that finds the store held passes, and the
    /// store stays beyond its capacity until the next, a quarter of its
    /// capacity written later; a failure is reported as an error event.
    fn evict(&self) {
        let mut eviction = self.eviction.lock().expect("no eviction panics starting");
        if eviction.as_ref().is_some_and(|under_way| !under_way.is_finished()) {
            return;
        }
        let (store, capacity, layout) = (self.store.clone(), self.capacity, self.layout);
        let evicting = move || {
            if let Err(error) = store.evict(capacity, Duration::ZERO, &layout) {
                tracing::error!("artifact store: the eviction of {} failed: {error}", store.root().display());
            }
        };
        match seismic_threads::spawn("seismic-evict", evicting) {
            Ok(under_way) => *eviction = Some(under_way),
            Err(error) => tracing::warn!("artifact store: the eviction of {} does not start: {error}", self.root().display()),
        }
    }

}

impl ArtifactStore for DirectoryStore {
    /// Read without a lock, marked used: an artifact is a content address
    /// and a pointer is checked whole by its reader.
    fn get(&self, namespace: &str, key: &ArtifactKey) -> Option<Vec<u8>> {
        self.store.fetch(&Self::artifact(namespace, key)).ok().flatten()
    }

    fn contains(&self, namespace: &str, key: &ArtifactKey) -> bool {
        self.root().join(Self::artifact(namespace, key)).is_file()
    }

    fn held(&self, namespace: &str, key: &ArtifactKey) -> Option<(Vec<u8>, HeldFile)> {
        let path = Self::artifact(namespace, key);
        let held = match self.store.hold(&path) {
            Ok(held) => held?,
            Err(error) => {
                tracing::warn!("artifact store: cannot hold {}: {error}", self.root().join(path).display());
                return None;
            }
        };
        let bytes = match held.bytes() {
            Ok(bytes) => bytes,
            Err(error) => {
                tracing::warn!("artifact store: cannot read {}: {error}", held.path().display());
                return None;
            }
        };
        Some((bytes, HeldFile::new(held.path().to_owned(), Box::new(held))))
    }

    /// A program's entries are unsynced: every reader checks them whole (an
    /// artifact against its pointer's digest, a pointer by decoding it) and
    /// misses one a crash left torn, which costs one compile. A probe answer
    /// is synced: it is kept from eviction, rare to write, and costly to
    /// form again.
    fn put(&self, namespace: &str, key: &ArtifactKey, bytes: &[u8]) {
        let durability = if namespace == crate::probes::NAMESPACE { Durability::Durable } else { Durability::Volatile };
        self.put_reported(namespace, key, bytes, durability);
    }
}
