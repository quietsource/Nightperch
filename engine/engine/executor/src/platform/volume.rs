//! A volume's reserve: what a writer to it (a model download) leaves free,
//! so that the OS and other programs keep room for their swap, caches and
//! logs.
//!
//! The reserve is what other programs may write to the volume within the
//! writer's reaction time, and nothing else: neither macOS nor Linux
//! reports a line of its own on a volume. Available space (`f_bavail`)
//! already leaves out what the filesystem reserves (ext4's reserved blocks),
//! and APFS's low-disk levels are notifications (`VQ_LOWDISK`,
//! `VQ_VERYLOWDISK`) that report no threshold.

use super::policy::machine_rate;
use seismic::ObservationError;
use std::io::Write as _;
use seismic::VolumeId;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// The bytes the write-rate probe writes and syncs.
const WRITE_PROBE_BYTES: usize = 64 << 20;

/// The interval a writer reads its volume at: a refused writer writes
/// nothing more, so this is its whole reaction to a reading. It is the
/// cadence of the download's volume writer (the download reserve), not of the
/// memory model, which has no fixed timers: it sizes only that writer's
/// margin, never a memory budget.
const VOLUME_READING_INTERVAL: Duration = Duration::from_millis(100);

/// The reserve of the volume one writer writes, and the space it leaves
/// that writer.
///
/// The writer asks for its space before each write, giving every byte it
/// has written to the volume so far. The volume is read again once a reading
/// interval has passed since the last reading; between readings, the space
/// is the last reading's less what the writer wrote since. Its margin
/// ([`Self::margin`]) is what other programs may write within one interval:
/// the steady fluctuation (the largest fall within one interval), plus the
/// fastest rate one program writes the volume at over the interval.
///
/// Other programs' writes are judged on available space plus the writer's
/// own written bytes: the writer's writes lower the one and raise the other
/// by the same bytes.
#[derive(Debug)]
pub struct VolumeReserve {
    /// The fastest rate one program writes the volume at before any reading
    /// of it: its sequential write rate ([`Self::of_volume`]).
    write_rate: f64,
    /// The largest fall of the judged space within one reading interval.
    fluctuation: u64,
    /// The fastest rate other programs were seen taking the volume at
    /// across readings, past the fluctuation.
    fastest: f64,
    last: Option<VolumeReading>,
}

#[derive(Clone, Copy, Debug)]
struct VolumeReading {
    at: Instant,
    space: u64,
    written: u64,
    /// Available space plus the writer's own written bytes.
    judged: u64,
}

impl VolumeReserve {
    /// A reserve before any reading of the volume: other programs write it
    /// at most at `write_rate` bytes a second.
    ///
    /// # Panics
    /// Where `write_rate` is not a positive finite rate: what bounds a take
    /// is measured, never zero.
    pub fn new(write_rate: f64) -> Self {
        assert!(write_rate.is_finite() && write_rate > 0.0, "a write rate is measured and positive, not {write_rate}");
        Self { write_rate, fluctuation: 0, fastest: 0.0, last: None }
    }

    /// The reserve of the volume holding `path` before any reading of it:
    /// its sequential write rate (bytes written to a new file there and
    /// synced, timed, then the file removed), the fastest one program writes
    /// it at.
    ///
    /// A generic figure of the volume, measured once: where `cache` names a
    /// kernel cache and the volume reports a UUID, the rate that cache's
    /// machine figures keep for it, measured and stored there when they
    /// keep none; elsewhere, measured.
    pub fn of_volume(path: &Path, volume: &VolumeId, cache: Option<&Path>) -> Result<Self, ObservationError> {
        let figure = cache.zip(volume.uuid.as_ref()).map(|(cache, uuid)| (cache, format!("volume-write:{uuid}")));
        Ok(Self::new(machine_rate(figure, || write_rate(path).map_err(|error| failed(path, error)))?))
    }

    /// The bytes the volume keeps free of its writer.
    pub fn margin(&self) -> u64 {
        let rate = self.write_rate.max(self.fastest);
        self.fluctuation.saturating_add((rate * VOLUME_READING_INTERVAL.as_secs_f64()) as u64)
    }

    /// The bytes the writer may still write at `at`, having written
    /// `written` so far; `available` reads the volume's available space, and
    /// is called once a reading interval has passed since the last reading.
    pub fn space<E>(&mut self, at: Instant, written: u64, available: impl FnOnce() -> Result<u64, E>) -> Result<u64, E> {
        if let Some(last) = self.last.filter(|last| at.duration_since(last.at) < VOLUME_READING_INTERVAL) {
            return Ok(last.space.saturating_sub(written.saturating_sub(last.written)));
        }
        let available = available()?;
        let judged = available.saturating_add(written);
        if let Some(last) = self.last {
            let fall = last.judged.saturating_sub(judged);
            let span = at.duration_since(last.at);
            if span <= VOLUME_READING_INTERVAL {
                self.fluctuation = self.fluctuation.max(fall);
            } else if fall > self.fluctuation {
                self.fastest = self.fastest.max(fall as f64 / span.as_secs_f64());
            }
        }
        let space = available.saturating_sub(self.margin());
        self.last = Some(VolumeReading { at, space, written, judged });
        Ok(space)
    }
}

fn failed(path: &Path, error: std::io::Error) -> ObservationError {
    ObservationError::Failed(format!("{}: {error}", path.display()))
}

/// The rate the volume holding the directory `path` takes a sequential
/// write at, synced, in bytes a second. The probe is a temporary file
/// ([`seismic_io::Temporary`]), removed when timed: one a process killed
/// while timing leaves is a temporary file every store's sweep removes.
fn write_rate(path: &Path) -> std::io::Result<f64> {
    let block = vec![0xA5_u8; 8 << 20];
    let (probe, mut file) = seismic_io::Temporary::create(path, std::ffi::OsStr::new("volume-write-probe"), seismic_io::Privacy::Shared)
        .map_err(std::io::Error::other)?;
    let started = Instant::now();
    for _ in 0..WRITE_PROBE_BYTES / block.len() {
        file.write_all(&block)?;
    }
    file.sync_all()?;
    let seconds = started.elapsed().as_secs_f64();
    drop(file);
    drop(probe);
    Ok(WRITE_PROBE_BYTES as f64 / seconds.max(f64::MIN_POSITIVE))
}

/// The reserves of the volumes this process writes, one per volume: the one
/// figure its writers' space ([`Self::space`]) and its fit
/// ([`super::Fit::with_volumes`]) read of each.
#[derive(Debug)]
pub struct VolumeReserves {
    /// The kernel cache whose machine figures keep each volume's write rate.
    cache: Option<PathBuf>,
    volumes: Mutex<BTreeMap<VolumeId, VolumeReserve>>,
}

impl VolumeReserves {
    pub fn new(cache: Option<PathBuf>) -> Self {
        Self { cache, volumes: Mutex::new(BTreeMap::new()) }
    }

    /// The volume holding the directory `path`, written by this process:
    /// its reserve kept from now on, its prior the volume's write rate as
    /// the kernel cache keeps it ([`VolumeReserve::of_volume`]).
    pub fn register(&self, path: &Path) -> Result<VolumeId, ObservationError> {
        let volume = seismic::volume_identity(path).map_err(|error| failed(path, error))?;
        let mut volumes = self.volumes();
        if !volumes.contains_key(&volume) {
            let reserve = VolumeReserve::of_volume(path, &volume, self.cache.as_deref())?;
            volumes.insert(volume.clone(), reserve);
        }
        Ok(volume)
    }

    /// Volume `volume`'s margin; none where this process writes it not.
    pub fn margin(&self, volume: &VolumeId) -> Option<u64> {
        self.volumes().get(volume).map(VolumeReserve::margin)
    }

    /// The space a writer to the directory `path` may still write, given
    /// every byte it has written there so far: its volume's
    /// [`VolumeReserve`], registered at the first call.
    pub fn space(self: Arc<Self>, path: PathBuf) -> impl Fn(u64) -> Result<u64, ObservationError> + Send + Sync + 'static {
        let registered = OnceLock::<VolumeId>::new();
        move |written| {
            let volume = match registered.get() {
                Some(volume) => volume,
                None => {
                    let volume = self.register(&path)?;
                    registered.get_or_init(|| volume)
                }
            };
            let mut volumes = self.volumes();
            let reserve = volumes.get_mut(volume).expect("a registered volume keeps its reserve");
            reserve.space(Instant::now(), written, || seismic::volume_available(&path).map(|available| available.value))
        }
    }

    fn volumes(&self) -> std::sync::MutexGuard<'_, BTreeMap<VolumeId, VolumeReserve>> {
        self.volumes.lock().expect("a volume reserve's reader does not panic")
    }
}
