//! A bounded, atomic JSON file store a host can keep records in
//! ([`JsonFileStore`]): one file per key, named by the digest of the key's
//! JSON, in the directory of its value's schema ([`Stored`]).

use crate::measure::{Reason, Record, RecordStore, StoreError};
use crate::statistics::Timing;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

/// A value a [`JsonFileStore`] keeps. Its schema names the directory its
/// values lie in, so a value written in another form, by another build, is
/// never read as one: a file there that does not decode, or is larger than
/// any value, is a broken store. A change to how the type serializes takes a
/// new schema.
pub trait Stored: Serialize + DeserializeOwned {
    /// The schema's name, which names a directory: letters, digits, `-`,
    /// `.` and `+` only.
    const SCHEMA: &'static str;

    /// Runtime schema name (defaults to `Self::SCHEMA`; may be overridden when
    /// a runtime-combined build identity is used so shader edits do not
    /// invalidate compile-time constants).
    fn schema() -> &'static str {
        Self::SCHEMA
    }
}

/// One JSON file per key, named by the digest of the key's JSON, in the
/// directory of its value's schema, kept in a [`seismic_io::Store`] at the
/// store's directory. A load reads without a lock (every value is published
/// whole); every store, removal and update of a key holds the key's record
/// lock ([`seismic_io::Store::lock`]), in this process or another, so no
/// write of a key falls inside another's update. A read is bounded by the
/// most bytes a value of its key can be written as, which its caller states.
/// A file that cannot be read, or holds no value of its schema, is an error.
pub struct JsonFileStore {
    directory: PathBuf,
    store: std::sync::OnceLock<seismic_io::Store>,
    /// When set, `Record::Unobtainable` entries stored through [`RecordStore`]
    /// are tagged with this scope (e.g. an executor build identity) and any
    /// `Record::Unobtainable` lacking or mismatching this scope loads as absent,
    /// while `Record::Measured` entries remain valid across scopes.
    unobtainable_scope: Option<String>,
}

fn error(error: impl std::fmt::Display) -> StoreError {
    StoreError(error.to_string())
}

/// The value `bytes` read from `path` hold.
fn value<V: DeserializeOwned>(path: &Path, bytes: &[u8]) -> Result<V, StoreError> {
    serde_json::from_slice(bytes).map_err(|cause| error(format!("{}: {cause}", path.display())))
}

impl JsonFileStore {
    /// The values kept in `directory`, created on the first store.
    pub fn new(directory: &Path) -> Self {
        Self {
            directory: directory.to_owned(),
            store: std::sync::OnceLock::new(),
            unobtainable_scope: None,
        }
    }

    /// As [`Self::new`], scoping [`Record::Unobtainable`] entries read and
    /// written through [`RecordStore`] to `scope` (for example the current
    /// executor build identity). [`Record::Measured`] entries remain valid
    /// across scopes, while [`Record::Unobtainable`] entries written without a
    /// scope or under a different scope load as absent so upgrades automatically
    /// re-attempt previously-unobtainable points.
    pub fn scoped_unobtainable(directory: &Path, scope: impl Into<String>) -> Self {
        let mut scope = scope.into();
        if scope.len() > MAX_UNOBTAINABLE_SCOPE_BYTES {
            let mut end = MAX_UNOBTAINABLE_SCOPE_BYTES;
            while !scope.is_char_boundary(end) {
                end -= 1;
            }
            scope.truncate(end);
        }
        Self {
            directory: directory.to_owned(),
            store: std::sync::OnceLock::new(),
            unobtainable_scope: Some(scope),
        }
    }

    fn store_handle(&self) -> Result<&seismic_io::Store, StoreError> {
        if let Some(store) = self.store.get() {
            return Ok(store);
        }
        let opened = seismic_io::Store::open(self.directory.clone(), seismic_io::Privacy::Shared)
            .map_err(|cause| error(format!("{}: {cause}", self.directory.display())))?;
        Ok(self.store.get_or_init(|| opened))
    }

    /// The directory values of `V` lie in, under the store's.
    fn schema<V: Stored>() -> PathBuf {
        let name = V::schema();
        assert!(
            name.bytes().all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'+'))
                && !name.starts_with('.'),
            "a stored schema names a directory: {:?}",
            name
        );
        PathBuf::from(name)
    }

    /// Where `key`'s value of `V` lies, under the store's directory.
    fn path<V: Stored>(&self, key: &impl Serialize) -> Result<PathBuf, StoreError> {
        let key = serde_json::to_vec(key).map_err(error)?;
        Ok(Self::schema::<V>().join(format!("{:x}.json", Sha256::digest(key))))
    }

    /// What failed at `path` under the store's directory.
    fn failed(&self, path: &Path) -> impl Fn(seismic_io::StoreError) -> StoreError + '_ {
        let path = self.directory.join(path);
        move |cause| error(format!("{}: {cause}", path.display()))
    }

    /// The value stored under `key`, none when none is.
    pub fn load<V: Stored>(&self, key: &impl Serialize, largest: u64) -> Result<Option<V>, StoreError> {
        let path = self.path::<V>(key)?;
        let bytes = self.store_handle()?.read(&path, largest).map_err(self.failed(&path))?;
        bytes.map(|bytes| value(&self.directory.join(&path), &bytes)).transpose()
    }

    /// Store `value` under `key`, atomically replacing what was stored
    /// there, the key's lock held; a value serializing larger than
    /// `largest`, the most [`Self::load`] of `key` reads, is an error and
    /// stores nothing.
    pub fn store<V: Stored>(&self, key: &impl Serialize, value: &V, largest: u64) -> Result<(), StoreError> {
        let path = self.path::<V>(key)?;
        let bytes = Self::encoded(&self.directory.join(&path), value, largest)?;
        let record = self.store_handle()?.lock(&path).map_err(self.failed(&path))?;
        record.write(&bytes, seismic_io::Durability::Durable).map_err(self.failed(&path))
    }

    /// `value` encoded, refusing a value larger than the `largest` bytes a
    /// read of `path` accepts.
    fn encoded<V: Stored>(path: &Path, value: &V, largest: u64) -> Result<Vec<u8>, StoreError> {
        let bytes = serde_json::to_vec(value).map_err(error)?;
        if bytes.len() as u64 > largest {
            return Err(error(format!(
                "{}: a value of {} bytes is larger than the {largest} bytes its key is read to",
                path.display(),
                bytes.len()
            )));
        }
        Ok(bytes)
    }

    /// Every value stored, each read bounded by `largest` as [`Self::load`]
    /// reads it, in no particular order; none where nothing was stored. A
    /// file that cannot be read, or holds no value, is an error.
    pub fn values<V: Stored>(&self, largest: u64) -> Result<Vec<V>, StoreError> {
        let directory = Self::schema::<V>();
        let store = self.store_handle()?;
        let mut values = Vec::new();
        for name in store.list(&directory).map_err(self.failed(&directory))? {
            if !name.ends_with(".json") {
                continue;
            }
            let path = directory.join(name);
            // None where it was removed since it was listed.
            if let Some(bytes) = store.read(&path, largest).map_err(self.failed(&path))? {
                values.push(value(&self.directory.join(&path), &bytes)?);
            }
        }
        Ok(values)
    }

    /// Remove the value of `V` under `key`, the key's lock held; nothing
    /// where none is stored.
    pub fn remove<V: Stored>(&self, key: &impl Serialize) -> Result<(), StoreError> {
        let path = self.path::<V>(key)?;
        let record = self.store_handle()?.lock(&path).map_err(self.failed(&path))?;
        record.remove().map_err(self.failed(&path))
    }

    /// Replace the value under `key` by `update` of it (none when none is
    /// stored, read bounded by `largest` as [`Self::load`] reads), the
    /// key's lock held from the read until the new value is in place, so
    /// every other store, removal or update of `key`, from this or another
    /// process, waits. `update` gives the new value, or none to remove the
    /// value, or why it refused, which leaves the value as it is; a new
    /// value larger than `largest` is an error and stores nothing, so what
    /// is stored always loads again. `update` must not reach this store's
    /// `key`: it would wait for itself.
    pub fn update<V: Stored, E>(
        &self,
        key: &impl Serialize,
        largest: u64,
        update: impl FnOnce(Option<V>) -> Result<Option<V>, E>,
    ) -> Result<Result<(), E>, StoreError> {
        let path = self.path::<V>(key)?;
        let shown = self.directory.join(&path);
        let record = self.store_handle()?.lock(&path).map_err(self.failed(&path))?;
        let held = record.read(largest).map_err(self.failed(&path))?.map(|bytes| value(&shown, &bytes)).transpose()?;
        match update(held) {
            Err(refused) => Ok(Err(refused)),
            Ok(None) => record.remove().map(Ok).map_err(self.failed(&path)),
            Ok(Some(value)) => {
                let bytes = Self::encoded(&shown, &value, largest)?;
                record.write(&bytes, seismic_io::Durability::Durable).map(Ok).map_err(self.failed(&path))
            }
        }
    }
}

/// Maximum byte length of a [`JsonFileStore::scoped_unobtainable`] scope tag.
const MAX_UNOBTAINABLE_SCOPE_BYTES: usize = 256;

/// On-disk JSON representation for scoped [`RecordStore`] access under the same
/// `"record.1"` schema as [`Record`]: `Measured` serializes identically to
/// `Record::Measured`, while `Unobtainable` carries an optional `scope` tag.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
enum DiskRecord {
    Measured(Timing),
    Unobtainable {
        reason: Reason,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        scope: Option<String>,
    },
}

impl Stored for DiskRecord {
    const SCHEMA: &'static str = Record::SCHEMA;
}

impl DiskRecord {
    fn largest_scoped() -> u64 {
        let widest = -f64::MIN_POSITIVE;
        let measured = Self::Measured(Timing {
            median: widest,
            interval: Some((widest, widest)),
            samples: u32::MAX,
        });
        let unobtainable = Self::Unobtainable {
            reason: Reason::new("\u{1}".repeat(Reason::BYTES)),
            scope: Some("\u{1}".repeat(MAX_UNOBTAINABLE_SCOPE_BYTES)),
        };
        [measured, unobtainable]
            .iter()
            .map(|record| {
                serde_json::to_vec(record)
                    .expect("a disk record serializes")
                    .len() as u64
            })
            .max()
            .expect("two disk records")
    }
}

impl Stored for Record {
    const SCHEMA: &'static str = "record.1";
}

/// Records under serializable keys, each read bounded by
/// [`Record::largest`] (or [`DiskRecord::largest_scoped`] when scoped).
impl<K: Serialize> RecordStore<K> for JsonFileStore {
    fn load(&self, key: &K) -> Result<Option<Record>, StoreError> {
        let Some(current_scope) = self.unobtainable_scope.as_deref() else {
            return JsonFileStore::load(self, key, Record::largest());
        };
        match JsonFileStore::load::<DiskRecord>(self, key, DiskRecord::largest_scoped())? {
            None => Ok(None),
            Some(DiskRecord::Measured(timing)) => Ok(Some(Record::Measured(timing))),
            Some(DiskRecord::Unobtainable { reason, scope }) => {
                Ok((scope.as_deref() == Some(current_scope)).then_some(Record::Unobtainable { reason }))
            }
        }
    }

    fn store(&self, key: &K, record: &Record) -> Result<(), StoreError> {
        let Some(current_scope) = self.unobtainable_scope.as_ref() else {
            return JsonFileStore::store(self, key, record, Record::largest());
        };
        let disk = match record {
            Record::Measured(timing) => DiskRecord::Measured(*timing),
            Record::Unobtainable { reason } => DiskRecord::Unobtainable {
                reason: reason.clone(),
                scope: Some(current_scope.clone()),
            },
        };
        JsonFileStore::store(self, key, &disk, DiskRecord::largest_scoped())
    }
}

/// Records held for as long as the store lives, for a host that keeps none
/// beyond it: each under its key's JSON.
#[derive(Default)]
pub struct HeldStore(std::cell::RefCell<std::collections::HashMap<Vec<u8>, Record>>);

impl<K: Serialize> RecordStore<K> for HeldStore {
    fn load(&self, key: &K) -> Result<Option<Record>, StoreError> {
        Ok(self.0.borrow().get(&serde_json::to_vec(key).map_err(error)?).cloned())
    }

    fn store(&self, key: &K, record: &Record) -> Result<(), StoreError> {
        self.0.borrow_mut().insert(serde_json::to_vec(key).map_err(error)?, record.clone());
        Ok(())
    }
}
