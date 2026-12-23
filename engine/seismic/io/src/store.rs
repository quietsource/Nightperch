//! Shared on-disk stores ([`Store`]): the one way any store that several
//! threads or processes write publishes, locks, updates, appends, evicts and
//! opens its files.
//!
//! A store is a directory, its root. Every process that names the same root
//! shares it, and the store owns everything under the root that is not its
//! embedder's own files:
//!
//! ```text
//! .lock              the store's lock ([`Store::shared`], [`Store::exclusive`])
//! .locks/<record>    each record's lock ([`Store::lock`]), named as the record
//! .<name>.<pid>.<n>.tmp
//!                    a write under way beside its target ([`Temporary`]), or a
//!                    directory being staged ([`Store::stage`]) or set aside
//!                    ([`Store::quarantine`])
//! .<name>.aside.tmp  the last version of the record `<name>`, set aside by a
//!                    replacement on a volume without POSIX semantics
//!                    ([`Replacement::SetAside`])
//! ```
//!
//! **Publication.** A file is written to a temporary file of its own beside
//! its target, synced where the publication is [`Durability::Durable`], and
//! renamed over the target in one step under the target's exclusive record
//! lock: a reader finds the target as it was or as it now is, never part
//! written. A temporary name is the process's id and a counter of the whole
//! process, created exclusively, so no two writers share one, whichever store,
//! thread or process they are; one a writer that died left is removed by the
//! store's next sweep ([`Store::evict`]) once it is [`ABANDONED`]. A directory
//! written over many steps is published the same way, from a stage of its
//! own ([`Staged`]), serialized under the target's exclusive record lock.
//!
//! **Volume contract.** Opening a store ([`Store::open`]) verifies once per
//! volume how a file another process holds open is replaced and unlinked
//! ([`Replacement`]):
//!
//! - [`Replacement::Atomic`]: in one step over open readers (native on POSIX;
//!   NTFS POSIX rename and delete semantics on Windows). Readers
//!   ([`Store::read`], [`Store::fetch`], [`Shared::read`]) stay lockless.
//! - [`Replacement::SetAside`]: Windows volumes without POSIX semantics
//!   (exFAT, FAT32, SMB shares), which rename an open file but neither
//!   rename over nor unlink one in place. The target is first renamed aside
//!   to `.<name>.aside.tmp`, then the new file renamed into place; the
//!   version set aside stays until the record's next replacement or removal
//!   discards it. A lockless reader that finds the target absent reads that
//!   version instead ([`Store::settled`]), so it still finds the record as it
//!   was or as it now is, and so does a listing ([`Store::list`]). Every
//!   exclusive holder of a record's lock first puts back a version a crash
//!   between the two renames cut off ([`Store::restored`]), and nothing a
//!   reader may hold open is unlinked under its own name: it is renamed to a
//!   name of its own first, so no name is left pending deletion.
//!
//! A volume that supports neither fails [`Store::open`] with
//! [`StoreError::UnsupportedVolume`]. Writers and removals stay serialized
//! under record locks on every volume.
//!
//! **Locks.** Two levels, both `std::fs::File::lock`, which holds across
//! threads (each through a file of its own) and processes alike, with strict
//! acquisition order (Level 1 before Level 2):
//!
//! - Level 1 — the store's lock (`.lock`): held shared ([`Shared`]) to read a
//!   consistent set of files or to publish under record locks
//!   ([`Shared::publish`], [`Shared::put_if_absent`]), exclusively
//!   ([`Exclusive`]) to read, write, append and remove them, and by eviction
//!   from its listing to its last removal.
//! - Level 2 — a record's lock (`.locks/<record>`): held exclusively by every
//!   mutation of that record ([`Record`], [`Shared::publish`],
//!   [`Shared::put_if_absent`], [`Staged::publish`], [`Store::quarantine`],
//!   [`Lease::write`]), and shared by readers that must pin the path against
//!   eviction or removal ([`Store::hold`], [`Store::try_share_owned`]).
//!
//! Lock files under `.locks/` are never unlinked while they can be held or
//! awaited: [`Record::remove`] and [`Lease`] drop remove only the record file
//! itself. Orphaned lock files are reclaimed exclusively by [`Store::evict`]
//! while it holds `.lock` exclusively (so no waiter can be opening or awaiting
//! any lock file) and only after closing its own probe handle.
//!
//! **Eviction** ([`Store::evict`]) removes the least recently used entries
//! beyond a capacity, as the embedder's [`Layout`] groups the files, under
//! the store's lock held exclusively, and passes over every file whose lock
//! a holder holds; with it go dead writers' temporary files and the lock
//! files no holder holds of records that are gone. It is opportunistic: one
//! that finds the store's lock held does nothing, and the next begins again.
//! Reading a file through the store's lock, fetching it ([`Store::fetch`])
//! or holding it refreshes its modification time, its use time.
//!
//! [`Privacy::Owner`] keeps every directory the store creates readable by
//! its owner alone (`0700`) and every file it writes (`0600`).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ffi::OsStr;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

/// What a store operation failed with.
#[derive(Debug)]
pub enum StoreError {
    /// A stored file was larger than the caller's read bound.
    TooLarge { path: PathBuf, len: u64, limit: u64 },
    /// A stored path was not a regular file.
    NotAFile { path: PathBuf },
    /// The volume holding the store can neither replace nor set aside a file
    /// another process holds open.
    UnsupportedVolume { path: PathBuf },
    /// An underlying filesystem operation failed.
    Io { operation: &'static str, path: PathBuf, source: std::io::Error },
    /// A staged directory publication failed and restoring the previous
    /// target also failed.
    RestoreFailed {
        target: PathBuf,
        aside: PathBuf,
        publish: std::io::Error,
        restore: std::io::Error,
    },
}

impl StoreError {
    fn io(operation: &'static str, path: &Path, source: std::io::Error) -> Self {
        Self::Io { operation, path: path.to_owned(), source }
    }

    /// The underlying I/O error kind, if this failure came from an OS call.
    pub fn io_kind(&self) -> Option<ErrorKind> {
        match self {
            Self::Io { source, .. } => Some(source.kind()),
            Self::RestoreFailed { publish, .. } => Some(publish.kind()),
            Self::TooLarge { .. } | Self::NotAFile { .. } | Self::UnsupportedVolume { .. } => None,
        }
    }
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge { path, len, limit } => {
                write!(f, "{}: {len} bytes is larger than the {limit} bytes it is read to", path.display())
            }
            Self::NotAFile { path } => write!(f, "{}: not a regular file", path.display()),
            Self::UnsupportedVolume { path } => {
                write!(f, "{}: volume can neither replace nor set aside open files", path.display())
            }
            Self::Io { operation, path, source } => {
                write!(f, "{operation} {}: {source}", path.display())
            }
            Self::RestoreFailed { target, aside, publish, restore } => {
                write!(
                    f,
                    "publish {} failed ({publish}) and restoring {} also failed ({restore})",
                    target.display(),
                    aside.display()
                )
            }
        }
    }
}

impl std::error::Error for StoreError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::RestoreFailed { publish, .. } => Some(publish),
            Self::TooLarge { .. } | Self::NotAFile { .. } | Self::UnsupportedVolume { .. } => None,
        }
    }
}

/// An OS failure classified once at the boundary so callers match on the
/// outcome instead of re-inspecting `std::io::Error`.
enum PathError {
    Absent(std::io::Error),
    Occupied(std::io::Error),
    Other(std::io::Error),
}

impl PathError {
    fn classify(error: std::io::Error) -> Self {
        #[cfg(windows)]
        {
            use windows_sys::Win32::Foundation::{
                ERROR_ALREADY_EXISTS, ERROR_DIR_NOT_EMPTY, ERROR_FILE_EXISTS, ERROR_FILE_NOT_FOUND,
                ERROR_PATH_NOT_FOUND,
            };
            match error.raw_os_error().map(|code| code as u32) {
                Some(ERROR_FILE_NOT_FOUND | ERROR_PATH_NOT_FOUND) => Self::Absent(error),
                Some(ERROR_DIR_NOT_EMPTY | ERROR_ALREADY_EXISTS | ERROR_FILE_EXISTS) => Self::Occupied(error),
                _ => Self::Other(error),
            }
        }
        #[cfg(not(windows))]
        {
            match error.kind() {
                ErrorKind::NotFound => Self::Absent(error),
                ErrorKind::DirectoryNotEmpty | ErrorKind::AlreadyExists | ErrorKind::NotADirectory => Self::Occupied(error),
                _ => Self::Other(error),
            }
        }
    }

    fn into_io(self) -> std::io::Error {
        match self {
            Self::Absent(error) | Self::Occupied(error) | Self::Other(error) => error,
        }
    }
}

/// Whether a publication survives the host's crash once it returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Durability {
    /// The file's bytes and its rename are synced before it returns.
    Durable,
    /// Visible whole or not at all, but a crash may lose it, or leave it
    /// torn on a filesystem that orders a rename before the data it names:
    /// for what every reader checks whole and can form again.
    Volatile,
}

/// Who may read what a store keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Privacy {
    /// As the process's umask leaves it.
    Shared,
    /// Its owner alone: directories `0700`, files `0600`.
    Owner,
}

impl Privacy {
    /// Options that open a file as this privacy says: an owner's is `0600`
    /// when created and never a link to a file elsewhere.
    #[cfg(unix)]
    pub fn options(self) -> OpenOptions {
        use std::os::unix::fs::OpenOptionsExt;
        let mut options = OpenOptions::new();
        if self == Privacy::Owner {
            options.mode(0o600).custom_flags(libc::O_NOFOLLOW);
        }
        options
    }

    /// Options that open a file as this privacy says: on Windows a file
    /// inherits its directory's access control.
    #[cfg(not(unix))]
    pub fn options(self) -> OpenOptions {
        OpenOptions::new()
    }

    /// Create the directory at `path` and every one above it, as this
    /// privacy says: each one created, and `path` whether created or not.
    pub fn directory(self, path: &Path) -> Result<(), StoreError> {
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true);
        #[cfg(unix)]
        if self == Privacy::Owner {
            use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
            builder.mode(0o700).create(path).map_err(|source| StoreError::io("create_dir", path, source))?;
            return fs::set_permissions(path, fs::Permissions::from_mode(0o700))
                .map_err(|source| StoreError::io("set_permissions", path, source));
        }
        builder.create(path).map_err(|source| StoreError::io("create_dir", path, source))
    }
}

/// A temporary file older than this belongs to a writer that died.
pub const ABANDONED: Duration = Duration::from_secs(60 * 60);

/// The suffix of every temporary name.
const UNPUBLISHED: &str = ".tmp";
/// The store's lock, under its root.
const LOCK: &str = ".lock";
/// The directory under the root of every record's lock.
const LOCKS: &str = ".locks";

/// Distinguishes every temporary name of this process.
static TEMPORARIES: AtomicU64 = AtomicU64::new(0);

/// Distinguishes every lease of this process.
static LEASES: AtomicU64 = AtomicU64::new(0);

/// Whether the file named `name` is a temporary one, which no reader reads.
fn unpublished(name: &OsStr) -> bool {
    let name = name.to_string_lossy();
    name.starts_with('.') && name.ends_with(UNPUBLISHED)
}

/// Whether `name` is one of the store's own files under its root.
fn owned(name: &OsStr) -> bool {
    name == LOCK || name == LOCKS
}

/// A name in `directory`, of `stem`, no other live temporary holds: the
/// process's id and a counter of the whole process.
fn temporary_name(directory: &Path, stem: &OsStr) -> PathBuf {
    let stem = stem.to_string_lossy();
    directory.join(format!(".{stem}.{}.{}{UNPUBLISHED}", std::process::id(), TEMPORARIES.fetch_add(1, Ordering::Relaxed)))
}

/// The directory `path` lives in.
fn parent(path: &Path) -> &Path {
    path.parent().expect("a stored path lives in a directory")
}

/// Whether `error` is a Windows volume refusing POSIX rename or delete
/// semantics, which only NTFS supports.
#[cfg(windows)]
fn posix_unsupported(error: &std::io::Error) -> bool {
    use windows_sys::Win32::Foundation::{ERROR_INVALID_FUNCTION, ERROR_INVALID_PARAMETER, ERROR_NOT_SUPPORTED};
    matches!(
        error.raw_os_error().map(|code| code as u32),
        Some(ERROR_INVALID_FUNCTION | ERROR_NOT_SUPPORTED | ERROR_INVALID_PARAMETER)
    )
}

/// Unlink a private temporary file on Windows: with NTFS POSIX delete
/// semantics where the volume has them, so its name is gone at once;
/// elsewhere marked for deletion once its last reader closes it. Either way
/// no reader looks for it under its private name.
#[cfg(windows)]
fn dispose(path: &Path) -> Result<(), PathError> {
    match dispose_posix(path) {
        Err(PathError::Other(error)) if posix_unsupported(&error) => fs::remove_file(path).map_err(PathError::classify),
        disposed => disposed,
    }
}

/// Unlink a private temporary file on Windows with NTFS POSIX delete semantics
/// (`FILE_DISPOSITION_FLAG_POSIX_SEMANTICS`).
#[cfg(windows)]
fn dispose_posix(path: &Path) -> Result<(), PathError> {
    use std::os::windows::{fs::OpenOptionsExt, io::AsRawHandle};
    use windows_sys::Win32::Storage::FileSystem::{
        DELETE, FILE_DISPOSITION_FLAG_DELETE, FILE_DISPOSITION_FLAG_POSIX_SEMANTICS,
        FILE_DISPOSITION_INFO_EX, FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_DELETE, FILE_SHARE_READ,
        FILE_SHARE_WRITE, FileDispositionInfoEx, SetFileInformationByHandle,
    };

    let file = OpenOptions::new()
        .access_mode(DELETE)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
        .map_err(PathError::classify)?;

    let info = FILE_DISPOSITION_INFO_EX {
        Flags: FILE_DISPOSITION_FLAG_DELETE | FILE_DISPOSITION_FLAG_POSIX_SEMANTICS,
    };
    // SAFETY: `file` is a valid handle opened with `DELETE` access, and `info`
    // is a valid `FILE_DISPOSITION_INFO_EX` matching its byte size.
    let ok = unsafe {
        SetFileInformationByHandle(
            file.as_raw_handle(),
            FileDispositionInfoEx,
            (&raw const info).cast(),
            std::mem::size_of::<FILE_DISPOSITION_INFO_EX>() as u32,
        )
    };
    if ok == 0 {
        return Err(PathError::classify(std::io::Error::last_os_error()));
    }
    Ok(())
}

/// Unlink the regular file or symlink at `path`. On Windows, renaming `path`
/// to a private temporary name before calling [`dispose`] ensures no lockless
/// reader can ever observe `path` in the window between
/// `SetFileInformationByHandle` and handle close (`STATUS_DELETE_PENDING`),
/// and lets a volume without POSIX delete semantics unlink a file a reader
/// holds open: its name is gone at once, its bytes once the reader closes it.
/// Only a temporary name is private already; a set-aside version
/// ([`aside_path`]) is not, as lockless readers open it by its name.
#[cfg(windows)]
fn unlink_file(path: &Path) -> Result<(), PathError> {
    let name = path.file_name().unwrap_or_else(|| OsStr::new("unlink"));
    if unpublished(name) && !name.to_string_lossy().ends_with(ASIDE) {
        return dispose(path);
    }
    let aside = temporary_name(parent(path), name);
    fs::rename(path, &aside).map_err(PathError::classify)?;
    dispose(&aside)
}

#[cfg(not(windows))]
fn unlink_file(path: &Path) -> Result<(), PathError> {
    fs::remove_file(path).map_err(PathError::classify)
}

/// How the volume holding a store replaces and unlinks a file another
/// process holds open (see the volume contract above).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Replacement {
    /// In one step over open readers: POSIX volumes, and NTFS with POSIX
    /// rename and delete semantics.
    Atomic,
    /// By renaming the open file aside first, which leaves the target absent
    /// between two renames under its writer's exclusive record lock: Windows
    /// volumes without POSIX semantics (exFAT, FAT32, SMB shares).
    SetAside,
}

#[inline(always)]
fn crash_point(_: &str) {}

/// The suffix of the name a replacement sets a record's last version aside
/// under ([`set_aside`]): `.<name>.aside.tmp`, beside the record. One name per
/// record, as one replacement of it runs at a time: a reader opens it without
/// listing the directory, which a rename under way may hide an entry from.
const ASIDE: &str = ".aside.tmp";

/// How many times a lockless reader looks at a record and its set-aside
/// version in turn before it finds the record absent ([`Store::settled`]).
const SETTLE_ROUNDS: usize = 8;

/// Where a replacement sets the last version of the record at `target` aside.
fn aside_path(target: &Path) -> PathBuf {
    let mut name = std::ffi::OsString::from(".");
    name.push(target.file_name().expect("a stored path has a name"));
    name.push(ASIDE);
    parent(target).join(name)
}

/// The record a file set aside by a replacement belongs to: the name in its
/// directory that `.<name>.aside.tmp` was set aside from. A temporary file is
/// no record, so nothing set aside of one is ever put back.
fn aside_of(name: &OsStr) -> Option<&str> {
    name.to_str()?
        .strip_prefix('.')?
        .strip_suffix(ASIDE)
        .filter(|record| !record.is_empty() && !unpublished(OsStr::new(record)))
}

/// The record the file named `name` in a store's directory stands for, as
/// [`Store::list`] lists it: its own name, or, for the version a replacement
/// set aside of a record, that record's. None for a temporary file or one of
/// the store's own. For an embedder that walks a store's directory itself.
pub fn published_name(name: &OsStr) -> Option<String> {
    match aside_of(name) {
        Some(record) => Some(record.to_owned()),
        None => (!unpublished(name) && !owned(name)).then(|| name.to_string_lossy().into_owned()),
    }
}

/// Put back the version a replacement set aside of the record at `target`,
/// when a crash between the replacement's two renames left the record
/// absent: whether one was put back. Its caller holds the record's lock
/// exclusively, or the store's while no holder holds the record's, so no
/// replacement is under way. Every exclusive holder of a record's lock puts
/// it back first, before it may write, append to, remove or discard anything
/// of the record ([`Store::restored`]).
fn restore_aside(target: &Path) -> bool {
    fs::symlink_metadata(target).is_err() && fs::rename(aside_path(target), target).is_ok()
}

/// Unlink the version set aside at `aside`, renaming it to a name of its own
/// first, so its readers keep it and the aside name is free at once.
fn discard_aside(aside: &Path) -> Result<(), PathError> {
    let discarded = temporary_name(parent(aside), aside.file_name().expect("an aside has a name"));
    fs::rename(aside, &discarded).map_err(PathError::classify)?;
    unlink_file(&discarded)
}

/// Rename `source` over `target`, whose exclusive record lock the caller
/// holds, setting the file at `target` aside first ([`aside_path`]): a
/// volume without POSIX semantics renames a file a reader holds open, but
/// renames nothing over it. The version set aside stays until the record's
/// next replacement or removal discards it, before anything else: the record
/// leaves its name only while that version is there, and the version leaves
/// only while the record has its name, so a lockless reader always finds one
/// of the two ([`Store::settled`]). What was set aside is put back should
/// `source` not move into place, and by the record's next exclusive holder or
/// sweep should the process die between the two renames ([`restore_aside`]):
/// the caller took the lock through [`Store::restored`], so a version a crash
/// cut off is back in place before this discards the one set aside.
fn set_aside(source: &Path, target: &Path) -> Result<(), StoreError> {
    let aside = aside_path(target);
    // The version the last replacement set aside.
    match discard_aside(&aside) {
        Ok(()) | Err(PathError::Absent(_)) => {}
        Err(error) => return Err(StoreError::io("rename", &aside, error.into_io())),
    }
    let set = match fs::rename(target, &aside).map_err(PathError::classify) {
        Ok(()) => true,
        Err(PathError::Absent(_)) => false,
        Err(error) => return Err(StoreError::io("rename", target, error.into_io())),
    };
    crash_point("set_aside:between_renames");
    if let Err(publish) = fs::rename(source, target) {
        if set {
            if let Err(restore) = fs::rename(&aside, target) {
                return Err(StoreError::RestoreFailed { target: target.to_owned(), aside, publish, restore });
            }
        }
        return Err(StoreError::io("rename", target, publish));
    }
    Ok(())
}

/// `FILE_SUPPORTS_POSIX_UNLINK_RENAME`: the volume renames over and unlinks
/// open files with POSIX semantics (NTFS; not FAT, exFAT or SMB shares).
#[cfg(windows)]
const FILE_SUPPORTS_POSIX_UNLINK_RENAME: u32 = 0x400;

/// How many times a volume probe is tried before it fails: a scanner or
/// indexer holding a probe file for a moment fails one try, not the store.
#[cfg(windows)]
const PROBE_TRIES: u32 = 3;

/// Verify once per volume root per process how the volume holding `root`
/// replaces and unlinks files lockless readers hold open: atomically where
/// the volume declares POSIX semantics, else by setting them aside. The
/// volume's own declaration decides, never a failed try, so a passing fault
/// cannot leave a POSIX volume setting files aside.
#[cfg(windows)]
fn probe_volume(root: &Path, privacy: Privacy) -> Result<Replacement, StoreError> {
    use std::collections::HashMap;
    use std::ffi::OsString;
    use std::os::windows::ffi::{OsStrExt, OsStringExt};
    use std::sync::{Mutex, OnceLock};
    use windows_sys::Win32::Storage::FileSystem::{GetVolumeInformationW, GetVolumePathNameW};

    static VERIFIED_VOLUMES: OnceLock<Mutex<HashMap<OsString, Replacement>>> = OnceLock::new();

    let volume_root = {
        let wide: Vec<u16> = root.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        let mut out = vec![0u16; wide.len().max(260)];
        // SAFETY: `wide` is NUL-terminated and `out` has capacity `out.len()`.
        let ok = unsafe { GetVolumePathNameW(wide.as_ptr(), out.as_mut_ptr(), out.len() as u32) };
        if ok == 0 {
            return Err(StoreError::io("volume_path", root, std::io::Error::last_os_error()));
        }
        let len = out.iter().position(|&c| c == 0).unwrap_or(out.len());
        OsString::from_wide(&out[..len])
    };

    let verified = VERIFIED_VOLUMES.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(&replacement) = verified.lock().expect("verified volumes lock").get(&volume_root) {
        return Ok(replacement);
    }

    let mut flags = 0u32;
    let wide_root: Vec<u16> = volume_root.encode_wide().chain(std::iter::once(0)).collect();
    // SAFETY: `wide_root` is NUL-terminated; every other out-parameter is null
    // with a zero size, which the call permits.
    let ok = unsafe {
        GetVolumeInformationW(
            wide_root.as_ptr(),
            std::ptr::null_mut(),
            0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &mut flags,
            std::ptr::null_mut(),
            0,
        )
    };
    if ok == 0 {
        return Err(StoreError::io("volume_information", root, std::io::Error::last_os_error()));
    }
    let replacement = match flags & FILE_SUPPORTS_POSIX_UNLINK_RENAME {
        0 => Replacement::SetAside,
        _ => Replacement::Atomic,
    };

    let mut tries = 0;
    loop {
        tries += 1;
        match replaces(root, privacy, replacement) {
            Ok(()) => break,
            Err(StoreError::Io { source, .. }) if posix_unsupported(&source) => {
                return Err(StoreError::UnsupportedVolume { path: root.to_owned() });
            }
            Err(error) if tries >= PROBE_TRIES => return Err(error),
            Err(_) => std::thread::sleep(Duration::from_millis(50)),
        }
    }
    verified.lock().expect("verified volumes lock").insert(volume_root, replacement);
    Ok(replacement)
}

/// Replace one probe file a reader holds open with another, and unlink that
/// while a reader holds it, as `replacement` does both: whether the volume
/// under `root` supports it.
#[cfg(windows)]
fn replaces(root: &Path, privacy: Privacy, replacement: Replacement) -> Result<(), StoreError> {
    let (probe_a, file_a) = Temporary::create(root, OsStr::new("volume-probe"), privacy)?;
    drop(file_a);
    let (probe_b, file_b) = Temporary::create(root, OsStr::new("volume-probe"), privacy)?;
    drop(file_b);

    let reader_a = File::open(probe_a.path()).map_err(|source| StoreError::io("open", probe_a.path(), source))?;
    probe_b.rename(probe_a.path(), replacement)?;
    drop(reader_a);

    let reader_b = File::open(probe_a.path()).map_err(|source| StoreError::io("open", probe_a.path(), source))?;
    unlink_record(probe_a.path()).map_err(|error| StoreError::io("remove_file", probe_a.path(), error.into_io()))?;
    let mut unlinked_a = std::mem::ManuallyDrop::new(probe_a);
    drop(std::mem::take(&mut unlinked_a.path));
    drop(reader_b);
    Ok(())
}

#[cfg(not(windows))]
fn probe_volume(_root: &Path, _privacy: Privacy) -> Result<Replacement, StoreError> {
    Ok(Replacement::Atomic)
}

/// Set the use time (the modification time) of the file or directory at
/// `path` to `when`.
fn touched(path: &Path, when: SystemTime) -> Result<(), StoreError> {
    let mut options = OpenOptions::new();
    #[cfg(not(windows))]
    options.read(true);
    // Setting a time takes `FILE_WRITE_ATTRIBUTES`, and opening a directory
    // `FILE_FLAG_BACKUP_SEMANTICS`.
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Storage::FileSystem::{FILE_FLAG_BACKUP_SEMANTICS, FILE_WRITE_ATTRIBUTES};
        options.access_mode(FILE_WRITE_ATTRIBUTES).custom_flags(FILE_FLAG_BACKUP_SEMANTICS);
    }
    options
        .open(path)
        .and_then(|file| file.set_modified(when))
        .map_err(|source| StoreError::io("set_modified", path, source))
}

/// Refresh the use time of the file at `path`: a stale one only makes its
/// entry an earlier eviction candidate.
fn used(path: &Path) {
    let _ = touched(path, SystemTime::now());
}

/// The bytes of the regular file at `path`, none if no file is there. A
/// file larger than `largest`, or anything at `path` that is no regular
/// file, is an error.
fn read_bounded(path: &Path, largest: u64) -> Result<Option<Vec<u8>>, StoreError> {
    let metadata = match fs::symlink_metadata(path).map_err(PathError::classify) {
        Ok(metadata) => metadata,
        Err(PathError::Absent(_)) => return Ok(None),
        Err(error) => return Err(StoreError::io("metadata", path, error.into_io())),
    };
    if !metadata.is_file() {
        return Err(StoreError::NotAFile { path: path.to_owned() });
    }
    if metadata.len() > largest {
        return Err(StoreError::TooLarge { path: path.to_owned(), len: metadata.len(), limit: largest });
    }
    let file = match File::open(path).map_err(PathError::classify) {
        Ok(file) => file,
        Err(PathError::Absent(_)) => return Ok(None),
        Err(error) => return Err(StoreError::io("open", path, error.into_io())),
    };
    // Pre-size from the file's length (+ 1 for the final EOF read) so large blobs never cascade
    // through `realloc` / `vm_copy` growth steps under `Take::read_to_end`.
    let initial = usize::try_from(metadata.len()).unwrap_or(0).saturating_add(1);
    let mut bytes = Vec::with_capacity(initial);
    file.take(largest.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|source| StoreError::io("read", path, source))?;
    if bytes.len() as u64 > largest {
        return Err(StoreError::TooLarge { path: path.to_owned(), len: bytes.len() as u64, limit: largest });
    }
    Ok(Some(bytes))
}

/// [`read_bounded`], marking the file used.
fn read_used(path: &Path, largest: u64) -> Result<Option<Vec<u8>>, StoreError> {
    let bytes = read_bounded(path, largest)?;
    if bytes.is_some() {
        used(path);
    }
    Ok(bytes)
}

/// Unlink the record at `path` and what a replacement set aside of it. The
/// aside goes first, while the record still has its name: no reader finds it
/// after the record is gone, and no holder or sweep puts it back as a version
/// a crash cut off ([`restore_aside`]). Every unlink of a record goes here.
fn unlink_record(path: &Path) -> Result<(), PathError> {
    match discard_aside(&aside_path(path)) {
        Ok(()) | Err(PathError::Absent(_)) => {}
        Err(error) => return Err(error),
    }
    unlink_file(path)
}

/// Remove the file at `path`, none being there no failure.
fn removed(path: &Path) -> Result<(), StoreError> {
    match unlink_record(path) {
        Ok(()) | Err(PathError::Absent(_)) => Ok(()),
        Err(error) => Err(StoreError::io("remove_file", path, error.into_io())),
    }
}

/// Remove the file at `path`, which a [`Store`] or [`Shared`] published,
/// none being there no failure, for a caller that serializes its removal
/// itself, without the record's lock. What a replacement set aside of it goes
/// first, as [`Shared::remove`] does: deleted on its own, the record would
/// leave that version behind, and the next exclusive holder or sweep would put
/// it back as one a crash cut off ([`restore_aside`]).
pub fn remove_published(path: &Path) -> std::io::Result<()> {
    removed(path).map_err(std::io::Error::other)
}

/// Sync `directory`, so a rename in it survives a crash.
#[cfg(unix)]
fn synced_directory(directory: &Path) -> Result<(), StoreError> {
    File::open(directory)
        .and_then(|file| file.sync_all())
        .map_err(|source| StoreError::io("sync_dir", directory, source))
}

/// Windows journals a rename with the volume's metadata, and opens no
/// directory as a file to sync it.
#[cfg(not(unix))]
fn synced_directory(_: &Path) -> Result<(), StoreError> {
    Ok(())
}

/// Open a lock file at `path`, creating parent directories as needed.
fn open_lock_file(privacy: Privacy, path: &Path) -> Result<File, StoreError> {
    privacy.directory(parent(path))?;
    let mut options = privacy.options();
    options.create(true).truncate(false).read(true).write(true);
    options.open(path).map_err(|source| StoreError::io("open_lock", path, source))
}

/// Map a store-relative `record` path to its lock file path under `locks`.
/// Prefixing directory components with `d.` and the leaf with `f.` makes it
/// impossible for a lock on a parent path (e.g. a repository) to collide with
/// a lock on a child path (e.g. a snapshot under that repository).
fn record_lock_path(locks: &Path, record: &Path) -> PathBuf {
    let mut path = locks.to_owned();
    let components: Vec<&OsStr> = record.iter().collect();
    if let Some((leaf, parents)) = components.split_last() {
        for dir in parents {
            let mut name = std::ffi::OsString::from("d.");
            name.push(dir);
            path.push(name);
        }
        let mut name = std::ffi::OsString::from("f.");
        name.push(leaf);
        path.push(name);
    }
    path
}

/// Inverse of [`record_lock_path`]: recover the store-relative record path
/// from a lock file path under `locks`.
fn lock_path_to_record(locks: &Path, lock: &Path) -> Option<PathBuf> {
    let relative = lock.strip_prefix(locks).ok()?;
    let components: Vec<&OsStr> = relative.iter().collect();
    let (leaf, parents) = components.split_last()?;
    let mut record = PathBuf::new();
    for dir in parents {
        record.push(dir.to_str()?.strip_prefix("d.")?);
    }
    record.push(leaf.to_str()?.strip_prefix("f.")?);
    Some(record)
}

/// Acquire `record`'s Level-2 lock under `root`, given that the caller already
/// holds the Level-1 `.lock` (shared or exclusive).
fn lock_record_under_store_lock(root: &Path, privacy: Privacy, record: &Path, holding: Holding) -> Result<Option<Locked>, StoreError> {
    let path = record_lock_path(&root.join(LOCKS), record);
    let file = open_lock_file(privacy, &path)?;
    match holding {
        Holding::Exclusive => file.lock().map_err(|source| StoreError::io("lock", &path, source))?,
        Holding::Shared => file.lock_shared().map_err(|source| StoreError::io("lock_shared", &path, source))?,
        Holding::Try => {
            if !taken(file.try_lock(), &path)? {
                return Ok(None);
            }
        }
        Holding::TryShared => {
            if !taken(file.try_lock_shared(), &path)? {
                return Ok(None);
            }
        }
    }
    Ok(Some(Locked { record: root.join(record), _file: file }))
}

/// Whether `file` still refers to the file currently linked at `path`.
#[cfg(unix)]
fn same_lock_file(file: &File, path: &Path) -> Result<bool, StoreError> {
    use std::os::unix::fs::MetadataExt;
    let held = file.metadata().map_err(|source| StoreError::io("metadata", path, source))?;
    match fs::metadata(path).map_err(PathError::classify) {
        Ok(on_disk) => Ok((held.dev(), held.ino()) == (on_disk.dev(), on_disk.ino())),
        Err(PathError::Absent(_)) => Ok(false),
        Err(error) => Err(StoreError::io("metadata", path, error.into_io())),
    }
}

#[cfg(windows)]
fn file_identity(file: &File, path: &Path) -> Result<(u32, [u32; 2]), StoreError> {
    use std::os::windows::io::{AsRawHandle, RawHandle};
    #[repr(C)]
    #[derive(Default)]
    struct Information {
        attributes: u32,
        times: [u32; 6],
        volume_serial_number: u32,
        size: [u32; 2],
        links: u32,
        index: [u32; 2],
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetFileInformationByHandle(file: RawHandle, information: *mut Information) -> i32;
    }
    let mut information = Information::default();
    // SAFETY: a handle `file` owns, and a structure of the layout the call writes.
    if unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut information) } == 0 {
        return Err(StoreError::io("file_identity", path, std::io::Error::last_os_error()));
    }
    Ok((information.volume_serial_number, information.index))
}

/// Whether `file` still refers to the file currently linked at `path`.
#[cfg(windows)]
fn same_lock_file(file: &File, path: &Path) -> Result<bool, StoreError> {
    let held = file_identity(file, path)?;
    match File::open(path).map_err(PathError::classify) {
        Ok(on_disk) => Ok(held == file_identity(&on_disk, path)?),
        Err(PathError::Absent(_)) => Ok(false),
        Err(error) => Err(StoreError::io("open_lock", path, error.into_io())),
    }
}

/// Whether `file` still refers to the file currently linked at `path`.
#[cfg(not(any(unix, windows)))]
fn same_lock_file(_file: &File, path: &Path) -> Result<bool, StoreError> {
    match fs::metadata(path).map_err(PathError::classify) {
        Ok(_) => Ok(true),
        Err(PathError::Absent(_)) => Ok(false),
        Err(error) => Err(StoreError::io("metadata", path, error.into_io())),
    }
}

/// Acquire `record`'s Level-2 lock without holding Level-1 `.lock` across
/// blocking waits, preventing AB-BA deadlocks with [`Store::exclusive`] and
/// starvation of [`Store::evict`].
fn lock_record(root: &Path, privacy: Privacy, record: &Path, holding: Holding) -> Result<Option<Locked>, StoreError> {
    let store_lock_path = root.join(LOCK);
    match holding {
        Holding::Try | Holding::TryShared => {
            let store_lock = open_lock_file(privacy, &store_lock_path)?;
            store_lock
                .lock_shared()
                .map_err(|source| StoreError::io("lock_shared", &store_lock_path, source))?;
            lock_record_under_store_lock(root, privacy, record, holding)
        }
        Holding::Exclusive | Holding::Shared => {
            let path = record_lock_path(&root.join(LOCKS), record);
            loop {
                let store_lock = open_lock_file(privacy, &store_lock_path)?;
                store_lock
                    .lock_shared()
                    .map_err(|source| StoreError::io("lock_shared", &store_lock_path, source))?;
                let file = open_lock_file(privacy, &path)?;
                let acquired = match holding {
                    Holding::Exclusive => taken(file.try_lock(), &path)?,
                    Holding::Shared => taken(file.try_lock_shared(), &path)?,
                    Holding::Try | Holding::TryShared => unreachable!(),
                };
                if acquired {
                    drop(store_lock);
                    return Ok(Some(Locked { record: root.join(record), _file: file }));
                }
                // Release Level-1 `.lock` before blocking on Level-2 so
                // `Store::exclusive` and `Store::evict` are neither deadlocked
                // nor starved while waiting.
                drop(store_lock);
                match holding {
                    Holding::Exclusive => file.lock().map_err(|source| StoreError::io("lock", &path, source))?,
                    Holding::Shared => file.lock_shared().map_err(|source| StoreError::io("lock_shared", &path, source))?,
                    Holding::Try | Holding::TryShared => unreachable!(),
                }
                // Re-verify under Level-1 `.lock` shared that `path` was not
                // unlinked or replaced while waiting. Use non-blocking try so
                // holding Level-2 never blocks on an exclusive Level-1 holder;
                // if contended, release Level-2 and retry from Level-1 first.
                let store_lock = open_lock_file(privacy, &store_lock_path)?;
                if taken(store_lock.try_lock_shared(), &store_lock_path)? {
                    let same = same_lock_file(&file, &path)?;
                    drop(store_lock);
                    if same {
                        return Ok(Some(Locked { record: root.join(record), _file: file }));
                    }
                }
                drop(file);
            }
        }
    }
}

/// A temporary file: under a name no other live temporary holds, which
/// marks it as one to every store's sweep, removed when dropped. What a
/// store writes before it publishes it, and what a probe of a volume writes
/// and removes.
#[derive(Debug)]
pub struct Temporary {
    path: PathBuf,
}

impl Temporary {
    fn create_classified(directory: &Path, stem: &OsStr, privacy: Privacy) -> Result<(Self, File), (PathBuf, PathError)> {
        loop {
            let path = temporary_name(directory, stem);
            let mut options = privacy.options();
            options.read(true).write(true).create_new(true);
            // Only a dead writer of the same process id leaves the name taken.
            match options.open(&path).map_err(PathError::classify) {
                Ok(file) => return Ok((Self { path }, file)),
                Err(PathError::Occupied(_)) => continue,
                Err(error) => return Err((path, error)),
            }
        }
    }

    /// A new empty file in `directory`, named of `stem`, created
    /// exclusively, as `privacy` says.
    pub fn create(directory: &Path, stem: &OsStr, privacy: Privacy) -> Result<(Self, File), StoreError> {
        Self::create_classified(directory, stem, privacy)
            .map_err(|(path, error)| StoreError::io("create_temp", &path, error.into_io()))
    }

    /// A name in `directory`, of `stem`, that nothing holds yet: for what
    /// creates the file itself (a clone), which is removed when this is
    /// dropped.
    pub fn reserve(directory: &Path, stem: &OsStr) -> Self {
        Self { path: temporary_name(directory, stem) }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Rename the file over `target`, as `replacement` replaces what is
    /// there, which it then is: no longer removed.
    fn rename(self, target: &Path, replacement: Replacement) -> Result<(), StoreError> {
        match replacement {
            Replacement::Atomic => fs::rename(&self.path, target).map_err(|source| StoreError::io("rename", target, source))?,
            Replacement::SetAside => set_aside(&self.path, target)?,
        }
        let mut renamed = std::mem::ManuallyDrop::new(self);
        drop(std::mem::take(&mut renamed.path));
        Ok(())
    }
}

impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = unlink_file(&self.path);
    }
}

/// A store: the files under one root, shared by every process that names it.
#[derive(Debug)]
pub struct Store {
    root: PathBuf,
    privacy: Privacy,
    /// How its volume replaces and unlinks open files.
    replacement: Replacement,
    /// Bytes published since eviction last began ([`Store::written`]).
    written: AtomicU64,
}

impl Store {
    /// Open the store at `root`, creating `root` if absent and verifying once
    /// per volume how it replaces and unlinks open files ([`Replacement`]).
    pub fn open(root: PathBuf, privacy: Privacy) -> Result<Self, StoreError> {
        privacy.directory(&root)?;
        let replacement = probe_volume(&root, privacy)?;
        Ok(Self { root, privacy, replacement, written: AtomicU64::new(0) })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// How the store's volume replaces and unlinks open files.
    pub fn replacement(&self) -> Replacement {
        self.replacement
    }

    /// What `read` reads of the record at `record` without a lock. On a
    /// [`Replacement::SetAside`] volume a record found absent may be between
    /// the two renames of a replacement ([`set_aside`]): its last version is
    /// then set aside, whole, and read instead, as the record was. The record
    /// lacks its name only while that version is there, and the version is
    /// gone only while the record has its name, so the reader looks at each in
    /// turn: to miss both [`SETTLE_ROUNDS`] times, a writer would have to get
    /// halfway through a replacement between each of its looks. A record
    /// absent from both is absent.
    fn settled(&self, record: &Path, read: impl Fn(&Path) -> Result<Option<Vec<u8>>, StoreError>) -> Result<Option<Vec<u8>>, StoreError> {
        let bytes = read(record)?;
        if bytes.is_some() || self.replacement == Replacement::Atomic {
            return Ok(bytes);
        }
        let aside = aside_path(record);
        for _ in 0..SETTLE_ROUNDS {
            // Pending deletion, a discarded version fails to open: the record
            // has its name again.
            if let Ok(Some(bytes)) = read(&aside) {
                return Ok(Some(bytes));
            }
            if let Some(bytes) = read(record)? {
                return Ok(Some(bytes));
            }
        }
        Ok(None)
    }

    /// Bytes published through the store since eviction last began in this
    /// process: what its embedder decides from when to evict again.
    pub fn written(&self) -> u64 {
        self.written.load(Ordering::Relaxed)
    }

    /// Make `path` (absolute, under the root) hold what `write` writes to a
    /// file, as one atomic step, to `durability`. Caller holds the exclusive
    /// lock serializing `path`. On any failure `path` is as it was and no
    /// temporary file is left, unless the failure is syncing the rename
    /// itself, of a durable publication, after which the new file is visible
    /// but may not survive a crash.
    fn published(&self, path: &Path, durability: Durability, write: impl FnOnce(&mut File) -> std::io::Result<()>) -> Result<(), StoreError> {
        let directory = parent(path);
        let name = path.file_name().expect("a stored path has a name");
        let (temporary, mut file) = loop {
            self.privacy.directory(directory)?;
            match Temporary::create_classified(directory, name, self.privacy) {
                Ok(created) => break created,
                // An eviction removed the directory, emptied, since it was
                // created: create it again.
                Err((_, PathError::Absent(_))) => continue,
                Err((path, error)) => return Err(StoreError::io("create_temp", &path, error.into_io())),
            }
        };
        write(&mut file).map_err(|source| StoreError::io("write", temporary.path(), source))?;
        if durability == Durability::Durable {
            file.sync_all().map_err(|source| StoreError::io("sync_all", temporary.path(), source))?;
        }
        let length = file.metadata().map_err(|source| StoreError::io("metadata", temporary.path(), source))?.len();
        drop(file);
        crash_point("publish:before_rename");
        temporary.rename(path, self.replacement)?;
        self.written.fetch_add(length, Ordering::Relaxed);
        match durability {
            Durability::Durable => synced_directory(directory),
            Durability::Volatile => Ok(()),
        }
    }

    /// The store's lock held shared, waiting until no exclusive holder holds
    /// it: every file is as one writer left it while it lives, and no eviction
    /// runs. Also serves as the Level-1 proof required by [`Shared::publish`]
    /// and [`Shared::put_if_absent`].
    pub fn shared(&self) -> Result<Shared<'_>, StoreError> {
        let lock_path = self.root.join(LOCK);
        let lock = open_lock_file(self.privacy, &lock_path)?;
        lock.lock_shared().map_err(|source| StoreError::io("lock_shared", &lock_path, source))?;
        Ok(Shared { store: self, _lock: lock })
    }

    /// The store's lock held exclusively, waiting until no other holder holds
    /// it: no reader, other writer or eviction is among the files while it
    /// lives, nor is a record's lock being taken. A thread holding the
    /// store's lock takes it again only to wait for itself.
    pub fn exclusive(&self) -> Result<Exclusive<'_>, StoreError> {
        let lock_path = self.root.join(LOCK);
        let lock = open_lock_file(self.privacy, &lock_path)?;
        lock.lock().map_err(|source| StoreError::io("lock", &lock_path, source))?;
        Ok(Exclusive { store: self, _lock: lock })
    }

    /// The lock of the record at `record` under the root, held exclusively,
    /// waiting until no other holder holds it: what reads, writes and removes
    /// the record, which eviction leaves while it is held.
    pub fn lock(&self, record: &Path) -> Result<Record<'_>, StoreError> {
        Ok(Record { store: self, locked: self.waited(record, Holding::Exclusive)? })
    }

    /// [`Store::lock`], none while another holder holds the record, without
    /// waiting.
    pub fn try_lock(&self, record: &Path) -> Result<Option<Record<'_>>, StoreError> {
        Ok(self.locked(record, Holding::Try)?.map(|locked| Record { store: self, locked }))
    }

    /// [`Store::try_lock`], the hold borrowing nothing of its store.
    pub fn try_lock_owned(&self, record: &Path) -> Result<Option<OwnedRecord>, StoreError> {
        Ok(self.locked(record, Holding::Try)?.map(|locked| OwnedRecord { _locked: locked }))
    }

    /// A lease of this process among the holders of `directory`: the record
    /// `<directory>/<pid>.<n>`, published empty, which its holder may publish
    /// again ([`Lease::write`]) and whose lock it holds until the lease is
    /// dropped, which removes the record file. [`Store::leases`] finds it
    /// meanwhile, from whichever process, and removes it once its holder is
    /// gone unawares.
    pub fn lease(&self, directory: &Path) -> Result<Lease, StoreError> {
        let record = directory.join(format!("{}.{}", std::process::id(), LEASES.fetch_add(1, Ordering::Relaxed)));
        let locked = self.waited(&record, Holding::Exclusive)?;
        locked.write(self, &[], Durability::Volatile)?;
        Ok(Lease { record, locked: Some(locked) })
    }

    /// The records of the live leases of `directory` ([`Store::lease`]), in
    /// whichever process, this one's among them: each whose lock a holder
    /// holds. A lease no holder holds is a gone holder's, and is removed.
    pub fn leases(&self, directory: &Path) -> Result<Vec<PathBuf>, StoreError> {
        let mut live = Vec::new();
        for name in self.list(directory)? {
            let record = directory.join(name);
            match self.try_lock(&record)? {
                Some(gone) => gone.remove()?,
                None => live.push(record),
            }
        }
        Ok(live)
    }

    /// [`Store::lock`], the hold borrowing nothing of its store.
    pub fn lock_owned(&self, record: &Path) -> Result<OwnedRecord, StoreError> {
        Ok(OwnedRecord { _locked: self.waited(record, Holding::Exclusive)? })
    }

    /// The record's lock held shared with its other readers, borrowing
    /// nothing of its store, none while an exclusive holder holds it, without
    /// waiting.
    pub fn try_share_owned(&self, record: &Path) -> Result<Option<OwnedRecord>, StoreError> {
        Ok(self.locked(record, Holding::TryShared)?.map(|locked| OwnedRecord { _locked: locked }))
    }

    /// [`Store::locked`] as a waiting `holding`, which always takes it.
    fn waited(&self, record: &Path, holding: Holding) -> Result<Locked, StoreError> {
        Ok(self.locked(record, holding)?.expect("a waiting lock is taken once its holders are gone"))
    }

    /// The record's lock held as `holding` says, none where it is a try and
    /// another holder holds it.
    fn locked(&self, record: &Path, holding: Holding) -> Result<Option<Locked>, StoreError> {
        let locked = lock_record(&self.root, self.privacy, record, holding)?;
        if let (Some(locked), Holding::Exclusive | Holding::Try) = (&locked, holding) {
            self.restored(locked);
        }
        Ok(locked)
    }

    /// The record's lock taken exclusively under the store's lock, which its
    /// caller holds ([`Shared`], [`Exclusive`]), the record put back as its
    /// last replacement left it ([`Store::restored`]).
    fn locked_under_store_lock(&self, record: &Path) -> Result<Locked, StoreError> {
        let locked = lock_record_under_store_lock(&self.root, self.privacy, record, Holding::Exclusive)?
            .expect("a waiting lock is taken once its holders are gone");
        self.restored(&locked);
        Ok(locked)
    }

    /// Put the record `locked` holds exclusively back as its last
    /// replacement left it, should that replacement's writer have died
    /// between its renames ([`restore_aside`]): what every exclusive holder
    /// does first, before it writes, appends to or removes the record, so no
    /// version a crash cut off is discarded, appended past or left behind.
    fn restored(&self, locked: &Locked) {
        if self.replacement == Replacement::SetAside {
            restore_aside(&locked.record);
        }
    }

    /// The bytes of the record at `path` under the root, none if none is
    /// there, read without a lock: every record is published whole, and the
    /// volume replaces and unlinks it under open readers ([`Replacement`]).
    /// Larger than `largest`, or no regular file, is an error.
    pub fn read(&self, path: &Path, largest: u64) -> Result<Option<Vec<u8>>, StoreError> {
        self.settled(&self.root.join(path), |file| read_bounded(file, largest))
    }

    /// The bytes of the file at `path` under the root, none if none is there,
    /// read without a lock and marked used.
    pub fn fetch(&self, path: &Path) -> Result<Option<Vec<u8>>, StoreError> {
        self.settled(&self.root.join(path), |file| read_used(file, u64::MAX))
    }

    /// The names of the files in `directory` under the root, sorted, none if
    /// it is absent; temporary files and the store's own are none of them. A
    /// record found only as the version a replacement set aside of it, which
    /// a writer between its renames or a crash there leaves, is one of them:
    /// it is read as that version ([`Store::settled`]), and its next exclusive
    /// holder puts it back ([`Store::restored`]).
    pub fn list(&self, directory: &Path) -> Result<Vec<String>, StoreError> {
        let full = self.root.join(directory);
        let listing = match fs::read_dir(&full).map_err(PathError::classify) {
            Ok(listing) => listing,
            Err(PathError::Absent(_)) => return Ok(Vec::new()),
            Err(error) => return Err(StoreError::io("read_dir", &full, error.into_io())),
        };
        let mut names = BTreeSet::new();
        for item in listing {
            let name = item.map_err(|source| StoreError::io("read_dir", &full, source))?.file_name();
            names.extend(published_name(&name));
        }
        Ok(names.into_iter().collect())
    }

    /// The file at `path` under the root, a content address, opened and
    /// marked used, held under its own lock shared: eviction keeps it at its
    /// path while the hold lives. None if no file is there.
    pub fn hold(&self, path: &Path) -> Result<Option<Held>, StoreError> {
        let mut locked = self.waited(path, Holding::Shared)?;
        // No writer replaces the record while its lock is held shared: found
        // absent with a version set aside, it was cut off by a writer that
        // died between its renames. Its exclusive holder puts it back, once,
        // so the hold names the file it holds ([`Store::restored`]).
        if self.replacement == Replacement::SetAside
            && fs::symlink_metadata(&locked.record).is_err()
            && fs::symlink_metadata(aside_path(&locked.record)).is_ok()
        {
            drop(locked);
            drop(self.waited(path, Holding::Exclusive)?);
            locked = self.waited(path, Holding::Shared)?;
        }
        match File::open(&locked.record).map_err(PathError::classify) {
            Ok(file) => {
                used(&locked.record);
                Ok(Some(Held { file, locked }))
            }
            Err(PathError::Absent(_)) => Ok(None),
            Err(error) => Err(StoreError::io("open", &locked.record, error.into_io())),
        }
    }

    /// An empty directory staged for `target` under the root, beside it, as
    /// the store's privacy says, which [`Staged::publish`] renames into place
    /// whole under `target`'s exclusive record lock.
    pub fn stage(&self, target: &Path) -> Result<Staged, StoreError> {
        let full = self.root.join(target);
        let directory = parent(&full);
        let name = full.file_name().expect("a staged path has a name").to_owned();
        loop {
            self.privacy.directory(directory)?;
            let stage = temporary_name(directory, &name);
            match fs::create_dir(&stage).map_err(PathError::classify) {
                Ok(()) => {
                    self.privacy.directory(&stage)?;
                    return Ok(Staged {
                        root: self.root.clone(),
                        privacy: self.privacy,
                        relative: target.to_owned(),
                        target: full,
                        stage,
                        published: false,
                    });
                }
                // Only a dead writer of the same process id leaves the name
                // taken; an eviction may have removed the directory, emptied.
                Err(PathError::Occupied(_) | PathError::Absent(_)) => continue,
                Err(error) => return Err(StoreError::io("create_dir", &stage, error.into_io())),
            }
        }
    }

    /// Set what is at `path` under the root (a file or directory where the
    /// store expects something else) aside, under a temporary name beside
    /// it, serialized under `path`'s exclusive record lock.
    pub fn quarantine(&self, path: &Path) -> Result<(), StoreError> {
        let _held = self.waited(path, Holding::Exclusive)?;
        let full = self.root.join(path);
        // What a replacement set aside of it goes first, while it has its
        // name, as with an unlink ([`unlink_record`]): no holder or sweep puts
        // that version back in its place once it is quarantined.
        let set_aside = aside_path(&full);
        match discard_aside(&set_aside) {
            Ok(()) | Err(PathError::Absent(_)) => {}
            Err(error) => return Err(StoreError::io("rename", &set_aside, error.into_io())),
        }
        let aside = temporary_name(parent(&full), full.file_name().expect("a quarantined path has a name"));
        fs::rename(&full, &aside).map_err(|source| StoreError::io("rename", &full, source))?;
        // Its age is its quarantine's, so eviction keeps it its full span; a
        // link is aged by nothing, never followed to its target.
        if fs::symlink_metadata(&aside).is_ok_and(|metadata| !metadata.file_type().is_symlink()) {
            let _ = touched(&aside, SystemTime::now());
        }
        Ok(())
    }

    /// Remove the least recently used entries until the rest fit `capacity`
    /// bytes, as `layout` places each file, the store's lock held
    /// exclusively from the listing to the last removal.
    pub fn evict(&self, capacity: u64, grace: Duration, layout: &dyn Layout) -> Result<bool, StoreError> {
        // Counted from before the lock is tried: an eviction that passes is
        // begun again only once as much more is written.
        self.written.store(0, Ordering::Relaxed);
        let lock_path = self.root.join(LOCK);
        let lock = open_lock_file(self.privacy, &lock_path)?;
        if !taken(lock.try_lock(), &lock_path)? {
            return Ok(false);
        }
        let _held = Exclusive { store: self, _lock: lock };
        let locks = self.root.join(LOCKS);
        // Whether a holder holds the lock of the file at `path`: no lock is
        // taken while the store's is held exclusively, so one free now stays
        // free until the eviction ends, and the probe handle is dropped before
        // returning so zero handles remain open when unlinking an orphaned lock.
        let in_use = |path: &Path| {
            let lock = record_lock_path(&locks, path.strip_prefix(&self.root).expect("eviction walks under its root"));
            match OpenOptions::new().read(true).write(true).open(&lock).map_err(PathError::classify) {
                Ok(file) => !matches!(file.try_lock(), Ok(())),
                Err(PathError::Absent(_)) => false,
                Err(_) => true,
            }
        };
        let now = SystemTime::now();
        let recent = |used: SystemTime| match now.duration_since(used) {
            Ok(age) => age < grace,
            Err(_) => !grace.is_zero(),
        };
        let examining = Examining { store: self };
        let relative = |path: &Path| path.strip_prefix(&self.root).expect("eviction walks under its root").to_owned();
        let mut entries = HashMap::<Entry, Listed>::new();
        let mut shared = BTreeMap::<PathBuf, (u64, SystemTime, bool)>::new();
        let mut referenced = BTreeSet::<PathBuf>::new();
        let mut emptied = BTreeSet::<PathBuf>::new();
        let mut remove = |path: &Path, directory: bool| -> Result<(), std::io::Error> {
            let result = match directory {
                true => fs::remove_dir_all(path),
                false => unlink_record(path).map_err(PathError::into_io),
            };
            if result.is_ok() {
                emptied.insert(parent(path).to_owned());
            }
            result
        };
        let mut directories = vec![(self.root.clone(), false, false)];
        while let Some((directory, kept, dir_in_use)) = directories.pop() {
            let Ok(listing) = fs::read_dir(&directory) else {
                continue;
            };
            for item in listing.flatten() {
                let Ok(metadata) = item.metadata() else {
                    continue;
                };
                let (name, path) = (item.file_name(), item.path());
                let modified = metadata.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                if unpublished(&name) {
                    // A replacement whose writer died between its two renames
                    // left the record absent and its last version set aside:
                    // no writer holds the record now, so it goes back. One a
                    // holder holds is left alone: its writer may be between
                    // the renames, and a version keeps the age it had.
                    if let Some(record) = aside_of(&name).map(|record| directory.join(record)) {
                        if in_use(&record) || restore_aside(&record) {
                            continue;
                        }
                    }
                    // Even aged, nothing is unlinked in place: an unlink
                    // renames it to a name of its own first ([`unlink_file`]),
                    // so a reader holding it open leaves no name pending
                    // deletion that the next replacement cannot set aside to.
                    if !dir_in_use && now.duration_since(modified).unwrap_or_default() > ABANDONED {
                        let _ = remove(&path, metadata.is_dir());
                    }
                    continue;
                }
                if directory == self.root && owned(&name) {
                    continue;
                }
                let place = |path: &Path| layout.place(&relative(path), &examining);
                if metadata.is_dir() {
                    let locked_dir = dir_in_use || in_use(&path);
                    match place(&path) {
                        Eviction::Apart => {}
                        placed => directories.push((path, kept || placed == Eviction::Kept, locked_dir)),
                    }
                    continue;
                }
                if kept {
                    continue;
                }
                let used_now = dir_in_use || in_use(&path);
                let (entry, order, pinned) = match place(&path) {
                    Eviction::Kept | Eviction::Apart => {
                        referenced.extend(layout.references(&relative(&path), &examining));
                        continue;
                    }
                    Eviction::Unreachable => {
                        if !recent(modified) && !used_now {
                            if let Err(error) = remove(&path, false) {
                                tracing::warn!("store {}: cannot remove {}, which nothing reaches: {error}", self.root.display(), path.display());
                            }
                        }
                        continue;
                    }
                    Eviction::Shared => {
                        shared.insert(relative(&path), (metadata.len(), modified, used_now));
                        continue;
                    }
                    Eviction::Alone => (Entry::Alone(path.clone()), 0, false),
                    Eviction::Pinned => (Entry::Alone(path.clone()), 0, true),
                    Eviction::Part { entry, order } => (Entry::Named(entry), order, false),
                };
                let references = layout.references(&relative(&path), &examining);
                let entry = entries.entry(entry).or_insert(Listed { pinned, used: SystemTime::UNIX_EPOCH, bytes: 0, paths: Vec::new(), references: Vec::new() });
                entry.pinned |= used_now;
                entry.used = entry.used.max(modified);
                entry.bytes += metadata.len();
                entry.paths.push((order, path));
                entry.references.extend(references);
            }
        }
        let mut entries = entries.into_values().collect::<Vec<_>>();
        entries.sort_by(|left, right| right.pinned.cmp(&left.pinned).then(right.used.cmp(&left.used)));
        let mut held = 0u64;
        for mut entry in entries {
            let added = entry.bytes
                + entry
                    .references
                    .iter()
                    .filter(|reference| !referenced.contains(*reference))
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .filter_map(|reference| shared.get(reference).map(|(bytes, _, _)| *bytes))
                    .sum::<u64>();
            if entry.pinned || recent(entry.used) || held + added <= capacity {
                held += added;
                referenced.extend(entry.references);
            } else {
                entry.paths.sort();
                for (_, path) in entry.paths {
                    let _ = remove(&path, false);
                }
            }
        }
        for (path, (_, modified, held)) in shared {
            if !referenced.contains(&path) && !recent(modified) && !held {
                let _ = remove(&self.root.join(path), false);
            }
        }
        // No record's lock is taken while the store's is held exclusively:
        // the lock of a record that is gone has zero open handles once no
        // holder holds it, so unlinking it cannot enter pending deletion.
        let mut directories = vec![locks.clone()];
        while let Some(directory) = directories.pop() {
            let Ok(listing) = fs::read_dir(&directory) else {
                continue;
            };
            for item in listing.flatten() {
                let path = item.path();
                if item.file_type().is_ok_and(|kind| kind.is_dir()) {
                    directories.push(path);
                } else {
                    let orphan = match lock_path_to_record(&locks, &path) {
                        Some(relative_record) => {
                            let record = self.root.join(relative_record);
                            fs::symlink_metadata(&record).is_err() && !in_use(&record)
                        }
                        // Pre-upgrade lock file without `d.`/`f.` prefixes:
                        // reclaim once no holder holds it.
                        None => match OpenOptions::new().read(true).write(true).open(&path).map_err(PathError::classify) {
                            Ok(file) => matches!(file.try_lock(), Ok(())),
                            Err(_) => false,
                        },
                    };
                    if orphan {
                        let _ = remove(&path, false);
                    }
                }
            }
        }
        while let Some(directory) = emptied.pop_last() {
            if directory != self.root && directory != locks && fs::remove_dir(&directory).is_ok() {
                emptied.insert(parent(&directory).to_owned());
            }
        }
        Ok(true)
    }
}

/// The store's Level-1 lock held shared: every file is as one writer left it
/// until this is dropped, no eviction runs, and per-record publications
/// ([`Shared::publish`], [`Shared::put_if_absent`]) acquire their Level-2
/// record lock directly under this hold.
#[must_use = "the files are held only while this lives"]
#[derive(Debug)]
pub struct Shared<'a> {
    store: &'a Store,
    _lock: File,
}

impl Shared<'_> {
    /// The file at `path` under the root, none if no file is there,
    /// refreshing its use time. Larger than `largest`, or no regular file,
    /// is an error.
    pub fn read(&self, path: &Path, largest: u64) -> Result<Option<Vec<u8>>, StoreError> {
        self.store.settled(&self.store.root.join(path), |file| read_used(file, largest))
    }

    /// Publish what `write` writes at `path` under the root, to `durability`,
    /// serialized under `path`'s exclusive record lock. A failure leaves no
    /// partial file.
    pub fn publish(&self, path: &Path, durability: Durability, write: impl FnOnce(&mut File) -> std::io::Result<()>) -> Result<(), StoreError> {
        let _record = self.store.locked_under_store_lock(path)?;
        self.store.published(&self.store.root.join(path), durability, write)
    }

    /// Publish `bytes` at `path` under the root, a content address, unless a
    /// file of their length is there already, which is then marked used:
    /// whether they were written.
    pub fn put_if_absent(&self, path: &Path, bytes: &[u8], durability: Durability) -> Result<bool, StoreError> {
        let full = self.store.root.join(path);
        if fs::symlink_metadata(&full).is_ok_and(|metadata| metadata.is_file() && metadata.len() == bytes.len() as u64) {
            used(&full);
            return Ok(false);
        }
        let _record = self.store.locked_under_store_lock(path)?;
        if fs::symlink_metadata(&full).is_ok_and(|metadata| metadata.is_file() && metadata.len() == bytes.len() as u64) {
            used(&full);
            return Ok(false);
        }
        self.store.published(&full, durability, |file| file.write_all(bytes))?;
        Ok(true)
    }
}

/// The files of a store, its lock held exclusively: no reader, record
/// holder, other writer or eviction is among them until this is dropped.
#[must_use = "the files are held only while this lives"]
#[derive(Debug)]
pub struct Exclusive<'a> {
    store: &'a Store,
    _lock: File,
}

impl Exclusive<'_> {
    /// The file at `path` under the root, none if no file is there, its use
    /// time as it was: what maintains the files reads them without using
    /// them. Larger than `largest`, or no regular file, is an error.
    pub fn examine(&self, path: &Path, largest: u64) -> Result<Option<Vec<u8>>, StoreError> {
        self.store.settled(&self.store.root.join(path), |file| read_bounded(file, largest))
    }

    /// Publish `bytes` at `path` under the root, to `durability`, serialized
    /// under `path`'s exclusive record lock. A failure leaves no partial file.
    pub fn write(&self, path: &Path, bytes: &[u8], durability: Durability) -> Result<(), StoreError> {
        let _record = self.store.locked_under_store_lock(path)?;
        self.store.published(&self.store.root.join(path), durability, |file| file.write_all(bytes))
    }

    /// Append `bytes` to the file at `path` under the root, created if
    /// absent, serialized under `path`'s exclusive record lock: every append
    /// of every holder lands whole, in turn.
    pub fn append(&self, path: &Path, bytes: &[u8]) -> Result<(), StoreError> {
        let _record = self.store.locked_under_store_lock(path)?;
        let full = self.store.root.join(path);
        self.store.privacy.directory(parent(&full))?;
        let mut options = self.store.privacy.options();
        options.create(true).append(true);
        options
            .open(&full)
            .and_then(|mut file| file.write_all(bytes))
            .map_err(|source| StoreError::io("append", &full, source))?;
        self.store.written.fetch_add(bytes.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    /// Remove the file at `path` under the root, if one is there, serialized
    /// under `path`'s exclusive record lock.
    pub fn remove(&self, path: &Path) -> Result<(), StoreError> {
        let _record = self.store.locked_under_store_lock(path)?;
        removed(&self.store.root.join(path))
    }

    /// [`Store::list`].
    pub fn list(&self, directory: &Path) -> Result<Vec<String>, StoreError> {
        self.store.list(directory)
    }
}

/// How a record's lock is taken.
#[derive(Clone, Copy)]
enum Holding {
    /// Exclusively, waiting for every other holder.
    Exclusive,
    /// Shared with every other shared holder, waiting for an exclusive one.
    Shared,
    /// Exclusively, or not at all while another holder holds it.
    Try,
    /// Shared, or not at all while an exclusive holder holds it.
    TryShared,
}

/// Whether a try took its lock: not while another holder holds it.
fn taken(tried: std::result::Result<(), std::fs::TryLockError>, path: &Path) -> Result<bool, StoreError> {
    match tried {
        Ok(()) => Ok(true),
        Err(std::fs::TryLockError::WouldBlock) => Ok(false),
        Err(std::fs::TryLockError::Error(error)) => Err(StoreError::io("try_lock", path, error)),
    }
}

/// A record's lock held.
#[derive(Debug)]
struct Locked {
    /// The record's path, absolute.
    record: PathBuf,
    _file: File,
}

impl Locked {
    fn read(&self, largest: u64) -> Result<Option<Vec<u8>>, StoreError> {
        read_bounded(&self.record, largest)
    }

    fn write(&self, store: &Store, bytes: &[u8], durability: Durability) -> Result<(), StoreError> {
        store.published(&self.record, durability, |file| file.write_all(bytes))
    }

    fn remove(self) -> Result<(), StoreError> {
        removed(&self.record)
    }
}

/// A record's lock, held: the record is this holder's to read, write and
/// remove until it is dropped, and eviction's to leave.
#[must_use = "the record is held only while this lives"]
#[derive(Debug)]
pub struct Record<'a> {
    store: &'a Store,
    locked: Locked,
}

impl Record<'_> {
    /// The record's bytes, none if no file is there. Larger than `largest`,
    /// or no regular file, is an error.
    pub fn read(&self, largest: u64) -> Result<Option<Vec<u8>>, StoreError> {
        self.locked.read(largest)
    }

    /// Publish `bytes` as the record, to `durability`. A failure leaves the
    /// record as it was.
    pub fn write(&self, bytes: &[u8], durability: Durability) -> Result<(), StoreError> {
        self.locked.write(self.store, bytes, durability)
    }

    /// Remove the record file if one is there. Its lock file stays until
    /// [`Store::evict`] reclaims it under the store's exclusive lock.
    pub fn remove(self) -> Result<(), StoreError> {
        self.locked.remove()
    }
}

/// A record's lock held, borrowing nothing of the store: exclusively
/// ([`Store::lock_owned`]), so no other holder reaches the record, or shared
/// with its other readers ([`Store::try_share_owned`]), until it is dropped;
/// eviction leaves the record meanwhile.
#[must_use = "the record is held only while this lives"]
#[derive(Debug)]
pub struct OwnedRecord {
    _locked: Locked,
}

/// A process's lease among the holders of a directory ([`Store::lease`]).
#[must_use = "the lease is held only while this lives"]
#[derive(Debug)]
pub struct Lease {
    record: PathBuf,
    locked: Option<Locked>,
}

impl Lease {
    /// The lease's record under the root.
    pub fn record(&self) -> &Path {
        &self.record
    }

    /// Publish `bytes` as the lease's record, to `durability`, under the
    /// exclusive record lock this lease already holds.
    pub fn write(&self, store: &Store, bytes: &[u8], durability: Durability) -> Result<(), StoreError> {
        let locked = self.locked.as_ref().expect("a live lease holds its lock");
        locked.write(store, bytes, durability)
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        if let Some(locked) = self.locked.take() {
            // One left behind is removed as a gone holder's ([`Store::leases`]).
            let _ = locked.remove();
        }
    }
}

/// A file a store keeps under a content address, open, held under its own
/// lock shared: eviction keeps it at its path while this lives.
#[derive(Debug)]
pub struct Held {
    file: File,
    locked: Locked,
}

impl Held {
    /// Where the store keeps it, which names this file while it is held.
    pub fn path(&self) -> &Path {
        &self.locked.record
    }

    /// Its bytes, read from the open file from its start.
    pub fn bytes(&self) -> Result<Vec<u8>, StoreError> {
        use std::io::Seek;
        let mut bytes = Vec::new();
        (&self.file)
            .seek(std::io::SeekFrom::Start(0))
            .and_then(|_| (&self.file).read_to_end(&mut bytes))
            .map_err(|source| StoreError::io("read", &self.locked.record, source))?;
        Ok(bytes)
    }
}

/// A directory being written beside its target, under a temporary name,
/// which [`Staged::publish`] renames into place whole under the target's
/// exclusive record lock: a reader finds the target as one publication left
/// it, or briefly absent while one replaces another, never part written. Its
/// writer fills it at [`Staged::path`], over as many steps as it needs.
/// Dropped unpublished, it is removed. Nothing of it is synced: a crash may
/// lose it, so its writer syncs what must survive before publishing it.
#[derive(Debug)]
pub struct Staged {
    root: PathBuf,
    privacy: Privacy,
    relative: PathBuf,
    target: PathBuf,
    stage: PathBuf,
    published: bool,
}

impl Staged {
    /// Where the directory is written until it is published.
    pub fn path(&self) -> &Path {
        &self.stage
    }

    /// Rename the stage into place under the target's exclusive record lock.
    /// A directory renames over no non-empty one, so what holds the target is
    /// first renamed aside under a temporary name and removed once this stage
    /// is in place. If renaming the stage fails and restoring the previous
    /// target also fails, [`StoreError::RestoreFailed`] is returned.
    pub fn publish(self) -> Result<(), StoreError> {
        self.try_publish().map_err(|(_staged, error)| error)
    }

    /// Rename the stage into place as [`Staged::publish`] does, returning the
    /// unpublished stage on failure so its writer may first take back what it
    /// moved into it before the stage is dropped and removed.
    pub fn try_publish(mut self) -> Result<(), (Self, StoreError)> {
        match self.publish_inner() {
            Ok(()) => Ok(()),
            Err(error) => Err((self, error)),
        }
    }

    fn publish_inner(&mut self) -> Result<(), StoreError> {
        let _held = lock_record(&self.root, self.privacy, &self.relative, Holding::Exclusive)?;
        let directory = parent(&self.target);
        let name = self.target.file_name().expect("a staged path has a name");
        let aside = match fs::symlink_metadata(&self.target).map_err(PathError::classify) {
            Ok(_) => {
                let aside = temporary_name(directory, name);
                fs::rename(&self.target, &aside).map_err(|source| StoreError::io("rename", &self.target, source))?;
                Some(aside)
            }
            Err(PathError::Absent(_)) => None,
            Err(error) => return Err(StoreError::io("metadata", &self.target, error.into_io())),
        };
        if let Err(publish) = fs::rename(&self.stage, &self.target) {
            if let Some(aside) = aside {
                if let Err(restore) = fs::rename(&aside, &self.target) {
                    return Err(StoreError::RestoreFailed {
                        target: self.target.clone(),
                        aside,
                        publish,
                        restore,
                    });
                }
            }
            return Err(StoreError::io("rename", &self.target, publish));
        }
        self.published = true;
        if let Some(aside) = aside {
            let meta = fs::symlink_metadata(&aside).map_err(|source| StoreError::io("metadata", &aside, source))?;
            match meta.is_dir() {
                true => fs::remove_dir_all(&aside).map_err(|source| StoreError::io("remove_dir_all", &aside, source))?,
                false => unlink_file(&aside).map_err(|error| StoreError::io("remove_file", &aside, error.into_io()))?,
            }
        }
        Ok(())
    }
}

impl Drop for Staged {
    fn drop(&mut self) {
        if !self.published {
            let _ = fs::remove_dir_all(&self.stage);
        }
    }
}

/// How eviction places a path under the root.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Eviction {
    /// Never removed, nor what it references; a directory so placed holds
    /// no entry, and only its abandoned temporary files are: its files are
    /// neither placed nor read for references.
    Kept,
    /// A directory another store owns, under its own lock: never walked.
    Apart,
    /// An entry of its own.
    Alone,
    /// An entry of its own that is never removed: counted first against the
    /// capacity, with what it references.
    Pinned,
    /// Part of the entry named `entry`, with every other file so named,
    /// removed in `order`, lowest first: the file that names the others
    /// goes first.
    Part { entry: String, order: u8 },
    /// A file entries share, by reference ([`Layout::references`]): counted
    /// with the most recently used entry that references it, and removed
    /// once nothing kept references it.
    Shared,
    /// A file nothing the embedder keeps reaches: the walk that places it so
    /// removes it, whatever the capacity, once it is not used within the
    /// grace. Of a directory, the walk reads only whether it is kept.
    Unreachable,
}

/// The embedder's layout: how eviction places each path under the root, a
/// directory before it walks it and each file in one it walks, examining
/// what it needs of the files to judge whether one is reachable, and what
/// each entry's or kept file references.
pub trait Layout {
    fn place(&self, path: &Path, examining: &Examining<'_>) -> Eviction;

    /// The shared files ([`Eviction::Shared`]) the file at `path`, an
    /// entry's or a kept one, references: kept while it is.
    fn references(&self, _path: &Path, _examining: &Examining<'_>) -> Vec<PathBuf> {
        Vec::new()
    }
}

impl<F: Fn(&Path, &Examining<'_>) -> Eviction> Layout for F {
    fn place(&self, path: &Path, examining: &Examining<'_>) -> Eviction {
        self(path, examining)
    }
}

/// The files as eviction's walk lets a layout read them: examined, their use
/// time as it was, under the store's lock the walk holds exclusively, so no
/// writer is between files that name one another.
pub struct Examining<'a> {
    store: &'a Store,
}

impl Examining<'_> {
    /// The file at `path` under the root, none if no file is there, read as
    /// a lockless reader reads it ([`Store::settled`]): a record's holder may
    /// be replacing it meanwhile. Larger than `largest`, or no regular file,
    /// is an error.
    pub fn examine(&self, path: &Path, largest: u64) -> Result<Option<Vec<u8>>, StoreError> {
        self.store.settled(&self.store.root.join(path), |file| read_bounded(file, largest))
    }
}

/// What eviction listed of one entry.
struct Listed {
    /// Whether it is never removed: pinned ([`Eviction::Pinned`]), or a
    /// file of it held.
    pinned: bool,
    /// When the latest of its files was used.
    used: SystemTime,
    bytes: u64,
    /// Its files, each with its order of removal.
    paths: Vec<(u8, PathBuf)>,
    /// The shared files its files reference.
    references: Vec<PathBuf>,
}

/// An entry eviction removes whole.
#[derive(PartialEq, Eq, Hash)]
enum Entry {
    /// A file of its own, by its path.
    Alone(PathBuf),
    /// The files the layout names one entry.
    Named(String),
}
