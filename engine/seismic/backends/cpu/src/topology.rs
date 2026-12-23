//! The CPU backend's memory kinds in the topology's terms.

use seismic_topology::{HostReads, KindMemory, KindReport, Reach};

/// The backend's one kind: host memory it allocates, which every contract
/// is allocated in.
pub fn kind() -> KindReport {
    KindReport {
        id: 0,
        name: "host memory".into(),
        reach: Reach::Mapped { reads: HostReads::Cached },
        memory: KindMemory::HostRam,
    }
}
