//! The GGUF header cache: every header fetched by range request, by its sha256, within a size
//! bound.
//!
//! Headers of one repository's files share their tokenizer, nearly all of each header's bytes. A
//! header is therefore stored as a recipe of segments: the array payload of each large metadata
//! entry ([`shared`]) is a chunk file named by its own sha256 and stored once however many headers
//! hold it, and the rest of the header (each such entry's key, type and count among it) is inline
//! in the recipe, which carries the sha256 of its own bytes. A header's skeleton
//! ([`HeaderCache::read_skeleton`]), its directory without those payloads, is read from its recipe
//! alone. The cache is bounded by the bytes of its recipes and the chunks they reference. Reading a
//! header marks it used; once the cache outgrows its capacity the least recently used headers are
//! evicted, except those pinned (installed packages and the release catalog's headers) by any
//! cache of the store that lives, in whichever process and of whichever release, and those used
//! within a grace period (an operation in flight). Chunks no recipe
//! references any more go with them. Every read verifies the recipe against its own sha256, and a
//! whole header's read verifies the assembled bytes against the header's, so an evicted, partially
//! evicted or damaged header is a miss that its caller re-fetches.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use seismic_io::{Durability, Eviction, Examining, Layout, Store};

use perchcore_artifacts::gguf::{Absence, Entry, HEADER_LIMIT, Skeleton, Walk, sha256, walk};

/// A metadata entry at least this large (a tokenizer's token list, scores, types or merges) is
/// shared between headers instead of read or stored again.
const SHARED_ENTRY_BYTES: usize = 64 * 1024;

/// Whether `entry` is stored once for every header holding it, and read from another header
/// holding it instead of fetched again.
pub(crate) fn shared(entry: &Entry<'_>) -> bool {
    entry.range().len() >= SHARED_ENTRY_BYTES
}

/// The default bound on the header cache's bytes.
pub(crate) const HEADER_CAPACITY_BYTES: u64 = 512 * 1024 * 1024;
/// A header used this recently is never evicted.
pub(crate) const HEADER_EVICTION_GRACE: Duration = Duration::from_secs(10 * 60);

/// Where the cache's files lie under the store's root: each header's recipe by its sha256, each
/// shared payload's chunk by its own, and each large entry's fixed part's list of the headers
/// holding it.
const RECIPES: &str = "blobs/gguf-headers";
const CHUNKS: &str = "blobs/gguf-header-chunks";
const HEADS: &str = "blobs/gguf-header-heads";
/// Each live cache's pins, one file of digests per cache, under the cache's own lease
/// ([`HeaderCache::all_pinned`]).
const PINS: &str = "blobs/gguf-header-pins";
/// A pin file is read to this: a digest's line is 65 bytes.
const PINS_BYTES: u64 = 16 * 1024 * 1024;
/// The kernel cache under the model cache's root (`ModelCache::kernel_directory`): a store of
/// its own, which eviction leaves apart.
const KERNELS: &str = "kernels";

/// What another header's read can borrow for one large entry: headers holding it, or the claim to
/// fetch it.
pub(crate) enum Lending {
    Lent(Vec<Vec<u8>>),
    Claimed(Claim),
}

/// The one read fetching a large entry no stored header holds; dropping it, once that read has
/// stored its header, lets the reads waiting for the entry borrow it.
pub(crate) struct Claim {
    key: String,
    done: tokio::sync::watch::Sender<bool>,
    flights: Arc<Mutex<BTreeMap<String, tokio::sync::watch::Receiver<bool>>>>,
}

impl Drop for Claim {
    fn drop(&mut self) {
        if let Ok(mut flights) = self.flights.lock() {
            flights.remove(&self.key);
        }
        let _ = self.done.send(true);
    }
}

/// Headers listed, and lent, per large entry's fixed part: the most recently seen first.
const MAX_HEAD_REFERENCES: usize = 2;
const HEADS_INDEX_BYTES: u64 = 4 * 1024;

const RECIPE_MAGIC: &[u8; 4] = b"MGHR";
const RECIPE_VERSION: u32 = 2;
/// Magic, version, the sha256 of the rest of the recipe and the segment count.
const RECIPE_PREAMBLE: usize = 4 + 4 + 32 + 4;
const INLINE: u8 = 0;
const CHUNK: u8 = 1;
const MAX_SEGMENTS: usize = 4096;

/// The header cache, in the model cache's store ([`seismic_io::Store`]), which every process
/// naming the cache root shares.
///
/// Recipes and chunks are content addresses: a recipe is the one encoding of its header, a chunk
/// its payload's bytes, so every writer of one writes what every other does, without a lock. A
/// header is read, whole or as its skeleton, under the store's lock held shared, so no eviction
/// removes a chunk between its recipe and its bytes; eviction holds it exclusively, from its
/// listing to its last removal, in whichever process it runs, so none evicts what another is
/// reading. What a skeleton's absent payloads are read from later is a chunk eviction may have
/// removed since: that read fails, and its caller discards the header and fetches it again. A
/// head's list of headers changes under its record's lock, from what it holds then, so no
/// header's reference is lost to another writer's.
/// Read-only bundled GGUF headers (such as the release `MAGPLAN5` header bundle) that
/// [`HeaderCache`] falls back to before hitting the network, so curated Explore models and
/// drafters share the exact same header-cache and assessment path as arbitrary Hugging Face models.
pub trait HeaderSeed: Send + Sync + std::fmt::Debug {
    /// Returns the raw GGUF header bytes matching `digest` (lowercase 64-char hex sha256).
    fn read_header(&self, digest: &str) -> Option<Vec<u8>>;
    /// Whether `digest` is available in this read-only seed.
    fn contains_header(&self, digest: &str) -> bool;
    /// Looks up a bundled header digest by Hugging Face `(repository, commit, path)`.
    fn lookup_file(&self, repository: &str, commit: &str, path: &str) -> Option<String>;
    /// Looks up a bundled header digest by full-file Hub SHA-256.
    fn lookup_content(&self, sha256: &str) -> Option<String>;
}

#[derive(Clone, Debug)]
pub(crate) struct HeaderCache {
    store: Arc<Store>,
    flights: Arc<Mutex<BTreeMap<String, tokio::sync::watch::Receiver<bool>>>>,
    capacity: u64,
    grace: Duration,
    /// The bytes of headers this process stored since its cache last evicted: the store's own
    /// count ([`Store::written`]) holds every index of the root too.
    written: Arc<AtomicU64>,
    /// Whether this process's cache has evicted once.
    evicted: Arc<AtomicBool>,
    /// Whether a background eviction is already in flight for this cache.
    evicting: Arc<AtomicBool>,
    /// This cache's pins as the store holds them, from the first [`HeaderCache::pin`].
    pins: Arc<Mutex<Option<Pins>>>,
    /// Optional immutable read-only header bundle checked on disk-cache misses.
    seed: Option<Arc<dyn HeaderSeed>>,
}

/// A cache's pins in the store: its lease among the caches that pin ([`Store::lease`]), whose
/// file names its digests, which it holds for as long as it lives, in whichever process: another's
/// eviction keeps the headers it names while the lease is held.
#[derive(Debug)]
struct Pins {
    lease: seismic_io::Lease,
    published: Option<BTreeSet<String>>,
}

#[derive(Debug, PartialEq, Eq)]
enum Segment {
    Inline(usize),
    Chunk { digest: [u8; 32], length: usize },
}

impl HeaderCache {
    /// The cache in `store`, bounded by `capacity` bytes of recipes and the chunks they reference,
    /// a header used within `grace` never evicted.
    pub(crate) fn new(store: Arc<Store>, capacity: u64, grace: Duration) -> Self {
        Self::with_seed(store, capacity, grace, None)
    }

    pub(crate) fn with_seed(
        store: Arc<Store>,
        capacity: u64,
        grace: Duration,
        seed: Option<Arc<dyn HeaderSeed>>,
    ) -> Self {
        Self {
            store,
            flights: Arc::new(Mutex::new(BTreeMap::new())),
            capacity,
            grace,
            written: Arc::new(AtomicU64::new(0)),
            evicted: Arc::new(AtomicBool::new(false)),
            evicting: Arc::new(AtomicBool::new(false)),
            pins: Arc::new(Mutex::new(None)),
            seed,
        }
    }

    pub(crate) fn lookup_seeded_file(
        &self,
        repository: &str,
        commit: &str,
        path: &str,
    ) -> Option<String> {
        self.seed.as_ref()?.lookup_file(repository, commit, path)
    }

    pub(crate) fn lookup_seeded_content(&self, sha256: &str) -> Option<String> {
        self.seed.as_ref()?.lookup_content(sha256)
    }

    fn recipe(digest: &str) -> PathBuf {
        Path::new(RECIPES).join(digest)
    }

    fn chunk(digest: &[u8; 32]) -> PathBuf {
        Path::new(CHUNKS).join(hex(digest))
    }

    /// The header with this sha256, marked used, or `None` when it isn't (completely) stored.
    pub(crate) fn read(&self, digest: &str) -> Option<Vec<u8>> {
        if !valid_digest(digest) {
            return None;
        }
        let disk_recipe = self
            .store
            .shared()
            .ok()
            .and_then(|shared| {
                let recipe = shared
                    .read(&Self::recipe(digest), HEADER_LIMIT as u64)
                    .ok()
                    .flatten()?;
                match self
                    .assemble(&shared, &recipe)
                    .filter(|header| hex_sha256(header) == digest)
                {
                    Some(header) => Some(Ok(header)),
                    None => Some(Err(recipe)),
                }
            });
        match disk_recipe {
            Some(Ok(header)) => return Some(header),
            Some(Err(recipe)) => self.discard(digest, &recipe),
            None => {}
        }
        self.seed
            .as_ref()
            .and_then(|seed| seed.read_header(digest))
            .filter(|header| hex_sha256(header) == digest)
    }

    /// The skeleton of the header with this sha256 (every chunk's payload absent), marked used,
    /// or `None` when it isn't stored with every chunk it names. Only its recipe is read, verified
    /// by its own sha256; a chunk is only checked to be there, of its length.
    pub(crate) fn read_skeleton(&self, digest: &str) -> Option<Skeleton> {
        if !valid_digest(digest) {
            return None;
        }
        let disk_recipe = self
            .store
            .shared()
            .ok()
            .and_then(|shared| {
                let recipe = shared
                    .read(&Self::recipe(digest), HEADER_LIMIT as u64)
                    .ok()
                    .flatten()?;
                match skeleton(&self.store.root().join(CHUNKS), &recipe) {
                    Some(skeleton) => Some(Ok(skeleton)),
                    None => Some(Err(recipe)),
                }
            });
        match disk_recipe {
            Some(Ok(skeleton)) => return Some(skeleton),
            Some(Err(recipe)) => self.discard(digest, &recipe),
            None => {}
        }
        self.seed
            .as_ref()
            .and_then(|seed| seed.read_header(digest))
            .filter(|header| hex_sha256(header) == digest)
            .map(|bytes| Skeleton {
                bytes,
                absent: Vec::new(),
            })
    }

    /// The bytes a recipe assembles, when it parses and every chunk it names is whole, read under
    /// the store's lock held shared.
    fn assemble(&self, shared: &seismic_io::Shared<'_>, recipe: &[u8]) -> Option<Vec<u8>> {
        let (segments, mut inline) = parse_recipe(recipe)?;
        let mut total = 0_usize;
        let mut inline_total = 0_usize;
        for segment in &segments {
            let length = match *segment {
                Segment::Inline(length) => {
                    inline_total = inline_total.checked_add(length)?;
                    length
                }
                Segment::Chunk { length, .. } => length,
            };
            total = total.checked_add(length)?;
            if total > HEADER_LIMIT {
                return None;
            }
        }
        if inline_total != inline.len() {
            return None;
        }
        let mut header = Vec::with_capacity(total);
        for segment in segments {
            match segment {
                Segment::Inline(length) => {
                    let (bytes, rest) = inline.split_at_checked(length)?;
                    header.extend_from_slice(bytes);
                    inline = rest;
                }
                Segment::Chunk { digest, length } => {
                    let chunk = shared.read(&Self::chunk(&digest), length as u64).ok().flatten()?;
                    if chunk.len() != length {
                        return None;
                    }
                    header.extend_from_slice(&chunk);
                }
            }
        }
        inline.is_empty().then_some(header)
    }

    /// Removes the recipe of `digest` that read as `recipe` and didn't assemble its header, and
    /// every chunk it names whose bytes aren't their name's, so the next write stores them again;
    /// under the store's lock held exclusively, so what it judges is what it removes: a recipe
    /// another writer stored again since is left.
    fn discard(&self, digest: &str, recipe: &[u8]) {
        let Ok(exclusive) = self.store.exclusive() else {
            return;
        };
        let path = Self::recipe(digest);
        if exclusive.examine(&path, HEADER_LIMIT as u64).ok().flatten().as_deref() == Some(recipe) {
            let _ = exclusive.remove(&path);
        }
        for segment in parse_table(recipe)
            .map(|(segments, _)| segments)
            .unwrap_or_default()
        {
            if let Segment::Chunk { digest, length } = segment {
                let chunk = Self::chunk(&digest);
                if exclusive
                    .examine(&chunk, length as u64)
                    .ok()
                    .flatten()
                    .is_none_or(|bytes| bytes.len() != length || sha256(&bytes) != digest)
                {
                    let _ = exclusive.remove(&chunk);
                }
            }
        }
    }

    /// Discards the header with this sha256 (a payload of its skeleton failed to read): its recipe,
    /// and every chunk it names whose bytes aren't their name's, so the next write stores them
    /// again.
    pub(crate) fn discard_header(&self, digest: &str) {
        if !valid_digest(digest) {
            return;
        }
        if let Some(recipe) = self.store.read(&Self::recipe(digest), HEADER_LIMIT as u64).ok().flatten() {
            self.discard(digest, &recipe);
        }
    }

    /// Whether the header with this sha256 is stored with every chunk it needs, marking it used
    /// for the read that follows; `read` still verifies it.
    pub(crate) fn contains(&self, digest: &str) -> bool {
        if !valid_digest(digest) {
            return false;
        }
        let on_disk = self.store.shared().ok().is_some_and(|shared| {
            let root = self.store.root();
            shared
                .read(&Self::recipe(digest), HEADER_LIMIT as u64)
                .ok()
                .flatten()
                .and_then(|recipe| recipe_chunks(&recipe))
                .is_some_and(|chunks| chunks.iter().all(|chunk| root.join(chunk).is_file()))
        });
        on_disk || self.seed.as_ref().is_some_and(|seed| seed.contains_header(digest))
    }

    /// Stores `header`, returning its sha256, and evicts the least recently used headers no live
    /// cache pins once the cache has outgrown its capacity: at this process's first write, and
    /// every eighth of its capacity it writes after.
    pub(crate) fn write(&self, header: &[u8]) -> String {
        let digest = hex_sha256(header);
        if header.len() > HEADER_LIMIT {
            return digest;
        }
        if !self.contains(&digest) {
            let walked = walk(header);
            if let Ok(Walk::Complete(layout)) = &walked {
                self.index_entries(header, &layout.entries, &digest);
            }
            // The chunks and the recipe naming them are written under the store's lock held
            // shared, so no eviction falls between a chunk found there and the recipe naming it.
            let Ok(writing) = self.store.shared() else {
                return digest;
            };
            let mut segments = Vec::new();
            let mut inline = Vec::new();
            let mut written = 0_u64;
            let mut cursor = 0;
            if let Ok(Walk::Complete(layout)) = &walked {
                for entry in layout.entries.iter().filter(|entry| shared(entry)) {
                    let range = entry.head().end..entry.end;
                    if range.start > cursor {
                        segments.push(Segment::Inline(range.start - cursor));
                        inline.extend_from_slice(&header[cursor..range.start]);
                    }
                    let bytes = &header[range];
                    let chunk = sha256(bytes);
                    // Every read verifies a chunk against its name, so a torn one is a miss.
                    if writing.put_if_absent(&Self::chunk(&chunk), bytes, Durability::Volatile).unwrap_or(false) {
                        written += bytes.len() as u64;
                    }
                    segments.push(Segment::Chunk {
                        digest: chunk,
                        length: bytes.len(),
                    });
                    cursor = entry.end;
                }
            }
            if cursor < header.len() {
                segments.push(Segment::Inline(header.len() - cursor));
                inline.extend_from_slice(&header[cursor..]);
            }
            // Replacing what is there, which did not hold the header (a recipe of another
            // version, or one whose chunks are gone): every writer writes this one encoding.
            let recipe = encode_recipe(&segments, &inline);
            if writing
                .publish(&Self::recipe(&digest), Durability::Volatile, |file| std::io::Write::write_all(file, &recipe))
                .is_ok()
            {
                written += recipe.len() as u64;
            }
            self.written.fetch_add(written, Ordering::Relaxed);
        }
        if !self.evicted.load(Ordering::Relaxed)
            || self.written.load(Ordering::Relaxed) >= self.capacity / 8
        {
            self.schedule_eviction();
        }
        digest
    }

    /// Runs eviction off the write path when inside a Tokio runtime so callers never hold
    /// shared-tokenizer claims or block incoming search checks on cache housekeeping; falls back
    /// to synchronous eviction outside an async runtime.
    fn schedule_eviction(&self) {
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            self.evict();
            return;
        };
        if self
            .evicting
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let cache = self.clone();
        handle.spawn_blocking(move || {
            struct Reset(Arc<AtomicBool>);
            impl Drop for Reset {
                fn drop(&mut self) {
                    self.0.store(false, Ordering::Release);
                }
            }
            let _reset = Reset(Arc::clone(&cache.evicting));
            cache.evict();
        });
    }

    /// Headers holding a large entry whose fixed part (key, type and element count) is `head`, from
    /// any repository: references for reading another file's header without fetching that entry
    /// (see `remote_header`). Each is verified against its digest; an evicted one is skipped.
    pub(crate) fn sharing(&self, head: &[u8]) -> Vec<Vec<u8>> {
        self.sharing_by_key(&hex_sha256(head))
    }

    fn sharing_by_key(&self, key: &str) -> Vec<Vec<u8>> {
        let Some(list) = self
            .store
            .read(&Path::new(HEADS).join(key), HEADS_INDEX_BYTES)
            .ok()
            .flatten()
        else {
            return Vec::new();
        };
        String::from_utf8_lossy(&list)
            .lines()
            .filter_map(|digest| self.read(digest))
            .take(1)
            .collect()
    }

    /// Headers holding a large entry whose fixed part is `head`, waiting for a read already
    /// fetching that entry to store its header; or, when none holds it and none is fetching it,
    /// the claim to fetch it, which tells the waiters when dropped (after the header is stored).
    pub(crate) async fn lend_or_claim(&self, head: &[u8]) -> Lending {
        let key = hex_sha256(head);
        loop {
            let cache = self.clone();
            let lookup_key = key.clone();
            let lent = perchcore_service_utils::blocking::run(move || {
                cache.sharing_by_key(&lookup_key)
            })
            .await;
            if !lent.is_empty() {
                return Lending::Lent(lent);
            }
            let waiting = {
                let Ok(mut flights) = self.flights.lock() else {
                    return Lending::Lent(Vec::new());
                };
                match flights.get(&key) {
                    Some(flight) => flight.clone(),
                    None => {
                        let (done, flight) = tokio::sync::watch::channel(false);
                        flights.insert(key.clone(), flight);
                        return Lending::Claimed(Claim {
                            key,
                            done,
                            flights: Arc::clone(&self.flights),
                        });
                    }
                }
            };
            let mut waiting = waiting;
            // A claim dropped without storing its header (a failed read) ends the wait too; the
            // loop then finds nothing and claims the entry itself.
            let _ = waiting.wait_for(|done| *done).await;
        }
    }

    /// Records, for each large entry of `header`, that this header holds it.
    fn index_entries(&self, header: &[u8], entries: &[Entry<'_>], digest: &str) {
        for entry in entries.iter().filter(|entry| shared(entry)) {
            self.index_head(&header[entry.head().start..entry.head().end], digest);
        }
    }

    /// Lists `digest` first among the headers holding the large entry whose fixed part is `head`,
    /// its record's lock held from the read to the write, so another writer's reference is never
    /// lost to this one.
    fn index_head(&self, head: &[u8], digest: &str) {
        let Ok(record) = self.store.lock(&Path::new(HEADS).join(hex_sha256(head))) else {
            return;
        };
        let list = record.read(HEADS_INDEX_BYTES).ok().flatten().unwrap_or_default();
        let listed = String::from_utf8_lossy(&list).into_owned();
        if listed.lines().any(|line| line == digest) {
            return;
        }
        let kept = std::iter::once(digest)
            .chain(listed.lines().filter(|line| valid_digest(line)))
            .take(MAX_HEAD_REFERENCES)
            .collect::<Vec<_>>()
            .join("\n");
        // A torn list holds lines that are no header's, which every reader skips.
        let _ = record.write(kept.as_bytes(), Durability::Volatile);
    }

    /// Evicts least recently used headers until the cache fits its capacity, keeping what every
    /// live cache pins ([`HeaderCache::all_pinned`]), recently used ones, and the chunks the
    /// headers kept reference ([`Headers`]). An eviction that finds the store held passes, and the
    /// next write evicts again.
    fn evict(&self) {
        let pinned = self.all_pinned();
        let layout = Headers { pinned: &pinned };
        match self.store.evict(self.capacity, self.grace, &layout) {
            Ok(true) => {
                self.evicted.store(true, Ordering::Relaxed);
                self.written.store(0, Ordering::Relaxed);
            }
            Ok(false) => {}
            Err(error) => tracing::warn!("header cache {}: eviction failed: {error}", self.store.root().display()),
        }
    }

    /// Pin `pinned` (the headers the installed packages and the release catalog need): published
    /// in the store as this cache's pins, under its lease, so every cache's eviction keeps them,
    /// in whichever process, while this cache lives. Its owner pins again whenever they change.
    pub(crate) fn pin(&self, pinned: BTreeSet<String>) {
        let mut own = self.pins.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if own.is_none() {
            match self.store.lease(Path::new(PINS)) {
                Ok(lease) => *own = Some(Pins { lease, published: None }),
                Err(error) => tracing::warn!("header cache {}: cannot hold its pins: {error}", self.store.root().display()),
            }
        }
        if let Some(pins) = own.as_mut().filter(|pins| pins.published.as_ref() != Some(&pinned)) {
            let lines = pinned.iter().map(|digest| format!("{digest}\n")).collect::<String>();
            match pins.lease.write(&self.store, lines.as_bytes(), Durability::Volatile) {
                Ok(()) => pins.published = Some(pinned),
                Err(error) => tracing::warn!("header cache {}: cannot publish its pins: {error}", self.store.root().display()),
            }
        }
    }

    /// What every live cache of the store pins, this one among them, in whichever process: each
    /// cache's published pins, which hold while its lease does; a gone cache's go
    /// ([`Store::leases`]).
    fn all_pinned(&self) -> BTreeSet<String> {
        let mut all = BTreeSet::new();
        let live = self.store.leases(Path::new(PINS)).unwrap_or_else(|error| {
            tracing::warn!("header cache {}: cannot list the pins: {error}", self.store.root().display());
            Vec::new()
        });
        for record in live {
            if let Ok(Some(bytes)) = self.store.read(&record, PINS_BYTES) {
                all.extend(String::from_utf8_lossy(&bytes).lines().filter(|line| valid_digest(line)).map(str::to_owned));
            }
        }
        all
    }
}

/// How the header cache's eviction places the files of the model cache's store: each recipe an
/// entry of its own, pinned where the caller pins it, referencing the chunks its table names,
/// which entries share; a file in the recipes that names no header, unreachable. A recipe whose
/// table does not parse (a damaged one, or one of another recipe version a build sharing the cache
/// writes) references nothing and is evicted as any other, least recently used first. The kernel
/// cache under the root is a store of its own, apart; `indexes` is not managed by header eviction
/// and can hold tens of thousands of entries, so it is left apart too rather than walked under the
/// exclusive store lock. Everything else under the root (head lists, pins, workspaces) is kept.
struct Headers<'a> {
    pinned: &'a BTreeSet<String>,
}

impl Layout for Headers<'_> {
    fn place(&self, path: &Path, _: &Examining<'_>) -> Eviction {
        if path == Path::new(KERNELS) || path == Path::new("indexes") {
            return Eviction::Apart;
        }
        if path == Path::new("blobs") || path == Path::new(RECIPES) || path == Path::new(CHUNKS) {
            // Walked, for what they hold.
            return Eviction::Alone;
        }
        let directory = path.parent().unwrap_or(Path::new(""));
        if directory == Path::new(CHUNKS) {
            return Eviction::Shared;
        }
        if directory != Path::new(RECIPES) {
            return Eviction::Kept;
        }
        let name = path.file_name().and_then(|name| name.to_str()).unwrap_or_default();
        match (valid_digest(name), self.pinned.contains(name)) {
            (false, _) => Eviction::Unreachable,
            (true, true) => Eviction::Pinned,
            (true, false) => Eviction::Alone,
        }
    }

    /// A recipe's chunks; no other file references any (a kept file beside them, as the local
    /// models' configuration at the root, is never read).
    fn references(&self, path: &Path, examining: &Examining<'_>) -> Vec<PathBuf> {
        if path.parent() != Some(Path::new(RECIPES)) {
            return Vec::new();
        }
        examining
            .examine(path, HEADER_LIMIT as u64)
            .ok()
            .flatten()
            .and_then(|recipe| recipe_chunks(&recipe))
            .unwrap_or_default()
    }
}

/// The chunks a recipe references, under the store's root, read from its segment table alone.
fn recipe_chunks(recipe: &[u8]) -> Option<Vec<PathBuf>> {
    let (segments, _) = parse_table(recipe)?;
    Some(
        segments
            .into_iter()
            .filter_map(|segment| match segment {
                Segment::Chunk { digest, .. } => Some(HeaderCache::chunk(&digest)),
                Segment::Inline(_) => None,
            })
            .collect(),
    )
}

/// `MGHR`, the format version, the sha256 of the rest, the segment count, each segment's kind,
/// length and (for a chunk) sha256, then the inline bytes in order.
fn encode_recipe(segments: &[Segment], inline: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(segments.len() as u32).to_le_bytes());
    for segment in segments {
        match segment {
            Segment::Inline(length) => {
                bytes.push(INLINE);
                bytes.extend_from_slice(&(*length as u64).to_le_bytes());
            }
            Segment::Chunk { digest, length } => {
                bytes.push(CHUNK);
                bytes.extend_from_slice(&(*length as u64).to_le_bytes());
                bytes.extend_from_slice(digest);
            }
        }
    }
    bytes.extend_from_slice(inline);
    [
        RECIPE_MAGIC.as_slice(),
        &RECIPE_VERSION.to_le_bytes(),
        sha256(&bytes).as_slice(),
        &bytes,
    ]
    .concat()
}

fn segment_count(preamble: &[u8]) -> Option<usize> {
    if preamble.get(..4)? != RECIPE_MAGIC
        || u32::from_le_bytes(preamble.get(4..8)?.try_into().ok()?) != RECIPE_VERSION
    {
        return None;
    }
    let count = u32::from_le_bytes(preamble.get(40..44)?.try_into().ok()?) as usize;
    (count <= MAX_SEGMENTS).then_some(count)
}

/// A whole recipe's segments and inline data, when its bytes are the ones its sha256 names.
fn parse_recipe(bytes: &[u8]) -> Option<(Vec<Segment>, &[u8])> {
    let (digest, rest) = bytes.get(8..)?.split_at_checked(32)?;
    if sha256(rest).as_slice() != digest {
        return None;
    }
    parse_table(bytes)
}

/// The skeleton a whole recipe describes: its inline bytes, with each chunk an absent payload
/// that its chunk file holds; `None` when a chunk file is missing or not its length (its bytes are
/// checked against its sha256 when they are read).
fn skeleton(chunks: &Path, recipe: &[u8]) -> Option<Skeleton> {
    let (segments, inline) = parse_recipe(recipe)?;
    let mut absent = Vec::new();
    // Where the next segment starts in the whole header, and the inline bytes before it.
    let (mut offset, mut held) = (0_usize, 0_usize);
    for segment in segments {
        let length = match segment {
            Segment::Inline(length) => {
                held += length;
                length
            }
            Segment::Chunk { digest, length } => {
                let file = chunks.join(hex(&digest));
                if !fs::metadata(&file)
                    .is_ok_and(|chunk| chunk.is_file() && chunk.len() == length as u64)
                {
                    return None;
                }
                absent.push(Absence {
                    offset,
                    length,
                    digest,
                    file,
                });
                length
            }
        };
        offset = offset
            .checked_add(length)
            .filter(|end| *end <= HEADER_LIMIT)?;
    }
    (held == inline.len()).then(|| Skeleton {
        bytes: inline.to_vec(),
        absent,
    })
}

/// A recipe's segments and the rest of its bytes, the inline data, read from its segment table
/// alone (its sha256 unchecked).
fn parse_table(bytes: &[u8]) -> Option<(Vec<Segment>, &[u8])> {
    let count = segment_count(bytes)?;
    let mut offset = RECIPE_PREAMBLE;
    let mut segments = Vec::with_capacity(count);
    for _ in 0..count {
        let kind = *bytes.get(offset)?;
        let length = usize::try_from(u64::from_le_bytes(
            bytes.get(offset + 1..offset + 9)?.try_into().ok()?,
        ))
        .ok()
        .filter(|length| *length <= HEADER_LIMIT)?;
        offset += 9;
        segments.push(match kind {
            INLINE => Segment::Inline(length),
            CHUNK => {
                let digest = bytes.get(offset..offset + 32)?.try_into().ok()?;
                offset += 32;
                Segment::Chunk { digest, length }
            }
            _ => return None,
        });
    }
    Some((segments, bytes.get(offset..)?))
}

fn hex_sha256(bytes: &[u8]) -> String {
    hex(&sha256(bytes))
}

fn hex(digest: &[u8; 32]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

pub(crate) fn valid_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}
