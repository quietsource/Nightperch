//! The memory reading of one opened device: the machine's status sampled
//! at the owner's events (a flight boundary, an own change's completion, an
//! OS pressure event, and while something stands that only a later reading
//! answers, the worker's timed reading, `perchcore_scheduler::worker::Reread`),
//! the domains the device uses observed in it, and the device's store
//! ledgers read from it. The OS's pressure events
//! ([`DeviceReader::watch_pressure`]) wake the owner where the OS gives them.

use crate::memory::ledger::{Changes, DeviceLedgers, DeviceReading, Sample, UnreadLedgers};
use crate::platform::{DomainReading, MemoryPolicyError, ReleaseRate};
use seismic::{Device, Devices};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// What the reader reads of the machine: one status sample a reading, every
/// domain the device uses observed in it, of the device's executor's grants
/// alone: no other executor's grant is read. Seismic's catalog reads the
/// live machine; a test gives the readings it decides on.
pub trait StatusReading {
    /// A sample with host RAM read now ([`DeviceReader::refresh`]).
    fn status(&self, device: &Device) -> seismic::Status;

    /// The time a reading is taken at now: what the ledgers order their
    /// readings by (`memory::ledger::Ledger::read`), the clock the owner
    /// reads memory by. The live machine's is the monotonic clock the
    /// owner's time counts; a test's is its owner's.
    fn now(&self) -> Instant {
        Instant::now()
    }

    /// Settle `device`'s driver memory and return the grant read in that
    /// query ([`seismic::Device::reconcile_driver_memory`]).
    fn reconcile(&self, device: &Device) -> Option<seismic::memory::Grant> {
        device.reconcile_driver_memory()
    }

    /// Whether a scripted pressure event arrived since this was last asked.
    fn take_pressure(&self) -> bool {
        false
    }

    /// One sample of `device`'s status, host RAM's among it, at one
    /// instant taken now on the owner's thread, `device`'s driver memory
    /// settled within it, which never waits ([`Sample::try_now`]): none
    /// where a change off its thread is beside it.
    fn sample(&self, device: &Device, changes: &Changes) -> Option<Sample> {
        Sample::try_with(changes, || self.reconcile(device), || self.now(), || self.status(device))
    }
}

impl StatusReading for Devices {
    fn status(&self, device: &Device) -> seismic::Status {
        self.device_status(device)
    }
}

/// The live machine's readings: a sample read where the owner asks for one.
pub struct MachineReading {
    devices: Rc<Devices>,
}

impl MachineReading {
    pub fn new(devices: Rc<Devices>) -> Self {
        Self { devices }
    }
}

impl StatusReading for MachineReading {
    fn status(&self, device: &Device) -> seismic::Status {
        StatusReading::status(&*self.devices, device)
    }
}

/// Whether a reader watches the OS's memory pressure events
/// ([`DeviceReader::watch_pressure`]).
enum Watch {
    /// The owner has not asked.
    Unasked,
    /// Its host RAM store's events wake it while the watch lives.
    Events { _watch: crate::memory::ledger::PressureWatch },
    /// The OS gives no unprivileged events (a Linux kernel or container
    /// without writable PSI triggers): the owner reads at its other events,
    /// and while a shortage, a wait or a deficit stands, at its timed
    /// readings (`perchcore_scheduler::worker::Reread`).
    Unwatchable,
}

/// The memory reading of one opened device together with the machine's
/// release rate: it exists from the device's opening to the load's end.
pub struct DeviceReader {
    reading: Rc<dyn StatusReading>,
    /// The machine's release rate the reader opened with.
    release: ReleaseRate,
    device: Rc<Device>,
    /// An OS pressure event came since the last reading asked
    /// ([`Self::pressured`]).
    pressured: Arc<AtomicBool>,
    /// Whether the reader watches the OS's pressure events
    /// ([`Self::watch_pressure`]).
    watch: Watch,
}

/// The room a load's search is held to: what the device's store ledgers
/// let a load's claims take at the reading the load holds
/// ([`DeviceReader::settled_read`]), every holding since counted
/// (`memory::ledger::DeviceReading::room_after`, `Estimate::room`): the one
/// authority on room the load's claims read too, and the room its plan
/// priced. The search's own heap is held as its grant in host RAM's store
/// (`GrantRole::Tuning`), grown to what this process's footprint grew by
/// since the search began at each decision, so the room it reads has
/// already taken it, and a later reading credits it as the process's own,
/// never as others'.
pub struct LoadRoom<'a> {
    reading: &'a DeviceReading,
    ledgers: &'a DeviceLedgers,
    /// The machine's release rate (`platform::ReleaseRate::of_machine`).
    release: crate::platform::ReleaseRate,
    grant: crate::memory::ledger::Grant,
}

impl<'a> LoadRoom<'a> {
    /// The room at `reading` of `ledgers`, its search's heap held from now.
    pub fn new(reading: &'a DeviceReading, ledgers: &'a DeviceLedgers, release: crate::platform::ReleaseRate) -> Self {
        let host = ledgers.host();
        let grant = host
            .change(|keeping| host.grant(&keeping.claims(), crate::memory::ledger::GrantRole::Tuning, 0))
            .expect("invariant violated: a grant of no bytes is refused");
        grant.attach(seismic::ProcessId::current());
        Self { reading, ledgers, release, grant }
    }
}

impl crate::TuningRoom for LoadRoom<'_> {
    /// The room at the load's reading with every holding since counted,
    /// the search's heap grown since it began among them: reads no OS
    /// figure but this process's footprint, so a search's decisions share
    /// the load's one reading.
    fn now(&self, device: &Device) -> crate::RoomNow {
        self.ledgers.changes().back(|claiming| self.grant.hold_growth(&claiming));
        let at = self.reading.room_after(self.ledgers);
        let host_bytes = match at.host.as_ref() {
            Some(host) => host.room(),
            None if at.device.dedicated() > 0 => at
                .device
                .os_ram_room()
                .saturating_sub(self.grant.held())
                .min(at.device.room()),
            None => at.device.room(),
        };
        crate::RoomNow {
            device_bytes: at.device.room(),
            host_bytes,
            host_shared: crate::memory::ledger::shares_host(device),
        }
    }

    fn release(&self) -> crate::platform::ReleaseRate {
        self.release
    }
}

impl DeviceReader {
    /// The reading of `device`, observed once, for a load.
    pub fn open(
        reading: Rc<dyn StatusReading>,
        release: ReleaseRate,
        device: Rc<Device>,
    ) -> Result<Self, MemoryPolicyError> {
        let status = reading.status(&device);
        let reader = Self { reading, release, device, pressured: Arc::new(AtomicBool::new(false)), watch: Watch::Unasked };
        reader.observe(&status)?;
        Ok(reader)
    }

    pub fn device(&self) -> &Rc<Device> {
        &self.device
    }

    /// The machine's release rate, which a load's search prices giving its
    /// inputs up by ([`LoadRoom::release`]).
    pub fn release_rate(&self) -> crate::platform::ReleaseRate {
        self.release
    }

    /// Observe every domain the device uses from a sample read now.
    pub fn refresh(&mut self) -> Result<Vec<DomainReading>, MemoryPolicyError> {
        let status = self.reading.status(&self.device);
        self.observe(&status)
    }

    /// Observe every domain the device uses from a sample read now, reconciling
    /// `HostRam`'s `physical_free_bytes` against `host`'s resident ledger (#614).
    pub fn refresh_reconciled(
        &mut self,
        host: &crate::memory::ledger::Ledger,
    ) -> Result<Vec<DomainReading>, MemoryPolicyError> {
        let status = self.reading.status(&self.device);
        let estimate = host.estimate();
        crate::platform::domain_readings_reconciled(&self.device, &status, Some(&estimate))
    }

    /// Watch the OS's memory pressure events from now on, where it gives
    /// any, through `host`, host RAM's ledger, whose store has the one
    /// watch every load in the process shares, each event counted there
    /// once (`memory::ledger::Ledger::watch_pressure`): each calls `wake`
    /// (the owner's), and marks the reader pressured until a reading asks
    /// ([`Self::pressured`]).
    ///
    /// # Panics
    /// Where it was asked already: one owner watches once.
    pub fn watch_pressure(&mut self, host: &crate::memory::ledger::Ledger, wake: impl Fn() + Send + Sync + 'static) {
        assert!(matches!(self.watch, Watch::Unasked), "invariant violated: a reader watches memory pressure twice");
        let pressured = self.pressured.clone();
        let watched = host.watch_pressure(move || {
            pressured.store(true, Ordering::Release);
            wake();
        });
        self.watch = match watched {
            Some(watch) => Watch::Events { _watch: watch },
            None => Watch::Unwatchable,
        };
    }

    /// Whether an OS pressure event came since this was last asked.
    pub fn pressured(&self) -> bool {
        self.pressured.swap(false, Ordering::AcqRel) || self.reading.take_pressure()
    }

    /// The pressure event [`Self::pressured`] just took stays owed: the
    /// reading it was taken for did not stand.
    pub fn repress(&self) {
        self.pressured.store(true, Ordering::Release);
    }

    /// The reading of `ledgers` at an owner's event, from a sample taken
    /// now on the owner's thread, which never waits
    /// ([`StatusReading::sample`]). None stands beside a change of ours off
    /// the owner's thread; the ledgers then keep their last reading, and the
    /// change's completion, which wakes the owner, is the event that reads
    /// again.
    #[must_use = "an owner decides only on a reading that stood"]
    pub fn read_at_event(&self, ledgers: &DeviceLedgers) -> Option<DeviceReading> {
        self.read_at_event_after(ledgers, false)
    }

    #[must_use = "an owner decides only on a reading that stood"]
    pub fn read_at_event_after(&self, ledgers: &DeviceLedgers, after_idle: bool) -> Option<DeviceReading> {
        let sample = self.reading.sample(&self.device, ledgers.changes())?;
        let outcome = ledgers.try_read_after(&self.device, &sample, after_idle);
        outcome.device_error.is_none().then_some(outcome.reading)
    }

    /// The reading a load holds from its start: `ledgers` read from a
    /// sample taken with no change of ours beside it, waiting for one under
    /// way to end (`memory::ledger::Sample::settled`). The
    /// load plans, searches and claims at it (design §5).
    pub fn settled_read(&self, ledgers: &DeviceLedgers) -> DeviceReading {
        self.settled_read_after(ledgers, false)
    }

    /// [`Self::settled_read`] with `after_idle` marking a baseline boundary
    /// (such as post-load/post-warm-up) so one-time initialization overhead is
    /// absorbed into `others` and `budget` without poisoning `guarantee`
    /// (`read.rise`) when no OS memory pressure events occurred.
    pub fn settled_read_after(&self, ledgers: &DeviceLedgers, after_idle: bool) -> DeviceReading {
        ledgers.read_after(&self.device, &self.settled_sample(ledgers.changes()), after_idle)
    }

    /// [`Self::settled_read`] of ledgers never read, opened with the
    /// device: their first reading, which gives the ledgers a load claims
    /// in ([`UnreadLedgers::read`]).
    pub fn read_opened(&self, ledgers: UnreadLedgers) -> (DeviceLedgers, DeviceReading) {
        let sample = self.settled_sample(ledgers.changes());
        ledgers.read(&self.device, &sample)
    }

    /// A sample of the device's stores beside `changes`, its ledgers'
    /// scope's, taken with none of them under way
    /// (`memory::ledger::Sample::settled`).
    fn settled_sample(&self, changes: &Changes) -> Sample {
        Sample::settled(changes, &self.device, || self.reading.now(), || self.reading.status(&self.device))
    }

    /// The readings of every domain the device uses in the status sample
    /// `status`.
    fn observe(&self, status: &seismic::Status) -> Result<Vec<DomainReading>, MemoryPolicyError> {
        crate::platform::domain_readings(&self.device, status)
    }
}
