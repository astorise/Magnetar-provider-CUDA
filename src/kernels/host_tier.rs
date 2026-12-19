//! A tier of page-locked host memory for whole expert tables (`support-qwen38-flash-next`, task
//! 4.2): the first tables a prompt reads from the files stay in host memory, and a later miss on
//! an expert of one of them is a copy to the Device instead of a read of the drive.
//!
//! A prompt reads the experts of every layer in turn, a cycle longer than the arena (6 GiB for
//! 35 GB of experts) and longer than the page cache (the host has 31 GB): a least-recently-used
//! cache of either finds nothing of a layer when the prompt comes back to it (run 48162809213:
//! 60,837 lookups, 0 hits, 29 GB read at the drive's 1.9 GB/s). Against such a cycle the best
//! cache keeps a fixed part of what it reads and never evicts it: it hits on that part whatever
//! the size of the cycle. This tier fills with the first tables a prompt meets, up to its limit,
//! and then holds them for good.
//!
//! The unit is a whole table, not a matrix: the loader's read-ahead joins the experts hinted a
//! megabyte apart into one run of the file, so a tier of scattered matrices would leave the drive
//! reading the same bytes (the gaps between them), while a tier of whole tables leaves it the
//! other tables only, read in order as before. The fill reads every expert of the table, the
//! ones a prompt does not route to as well (the read-ahead's blocks hold them anyway: the drive
//! reads the whole table), and only a prompt fills (a decode step's miss on a table that is not
//! held reads its one matrix as before, a table's worth of reads would stall it).
//!
//! The memory is one page-locked allocation a table, never freed before the cache is dropped; the
//! limit is what the caller asks for (`MAGNETAR_CUDA_EXPERT_HOST_TIER_MIB`, or `set_host_tier_mib`),
//! cut to a share of the host's (or the container's) memory so that the page-locked bytes cannot
//! take what the process and the page cache need. The Devices of one Provider share that share
//! (`govern-provider-tuning-and-host-memory`, P5): each Device's tier gets its part of it, so the
//! tiers together stay within what one tier could take before (one Device: unchanged). Each table
//! is also reserved in the Provider's pinned host memory budget ([`crate::pinned_host`]) before
//! it is allocated; a table the Runtime's quota does not leave room for is not taken, and its
//! matrices are read through the ring as before (the tier gives way first, P2).

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use cudarc::driver::{CudaContext, PinnedHostSlice};
use magnetar_core::TensorResourceId;

use crate::pinned_host::{Pinned, PinnedAccount, TIER_CLASS, page_rounded};

/// The share of the host's memory the tier may take at most.
const MEMORY_SHARE: f64 = 0.6;

/// One table of the tier.
struct TierTable {
    /// Owns the page-locked allocation; `base` points into it.
    _memory: PinnedHostSlice<u8>,
    /// Its bytes in the Provider's budget, given back with it.
    _pinned: Pinned,
    base: *mut u8,
    expert_bytes: usize,
    experts: u64,
    /// The bytes the tier held once this table was in: the table is served only while the
    /// tier's limit is at least that (a smaller limit set later serves a prefix of the tables,
    /// in the order they were read, as a tier of that size would have held them).
    through: u64,
}

// SAFETY: `base` points into `_memory`, which is `Send` and `Sync`; a table is only read once its
// fill has finished, and never written again.
unsafe impl Send for TierTable {}

/// The memory of a table being filled: allocated, not yet part of the tier.
pub(super) struct Fill {
    memory: PinnedHostSlice<u8>,
    pinned: Pinned,
    base: *mut u8,
}

impl Fill {
    /// The address the table's `offset`th byte is read to.
    pub(super) fn address(&self, offset: usize) -> *mut u8 {
        // SAFETY: the caller keeps `offset` within the allocation it asked for.
        unsafe { self.base.add(offset) }
    }
}

/// The tier: the tables it holds.
#[derive(Default)]
pub(super) struct HostTier {
    tables: HashMap<TensorResourceId, TierTable>,
    /// The bytes of the tables it holds.
    held_bytes: u64,
    /// A page-locked allocation failed: the tier takes no more tables.
    closed: bool,
    /// The quota refused a table (said once; a later, smaller table may still fit).
    refused: bool,
}

impl HostTier {
    /// Whether the tier holds `table`.
    pub(super) fn has_table(&self, table: &TensorResourceId) -> bool {
        self.tables.contains_key(table)
    }

    /// Whether the tier holds expert `expert` of `table` within a tier of `limit` bytes.
    pub(super) fn holds(&self, table: &TensorResourceId, expert: u64, limit: u64) -> bool {
        self.tables
            .get(table)
            .is_some_and(|held| expert < held.experts && held.through <= limit)
    }

    /// The bytes of expert `expert` of `table`, if the tier holds them.
    pub(super) fn expert(&self, table: &TensorResourceId, expert: u64) -> Option<&[u8]> {
        let held = self
            .tables
            .get(table)
            .filter(|held| expert < held.experts)?;
        // SAFETY: the table was inserted after its fill, within its allocation, and is never
        // written again.
        Some(unsafe {
            std::slice::from_raw_parts(
                held.base.add(expert as usize * held.expert_bytes),
                held.expert_bytes,
            )
        })
    }

    /// Room for a table of `bytes`, when the tier would stay under `limit` bytes, `account`'s
    /// budget has room for it, and the tier has not failed an allocation; `None` otherwise (the
    /// table's matrices are read into staging buffers as before).
    pub(super) fn allocate(
        &mut self,
        context: &Arc<CudaContext>,
        account: &PinnedAccount,
        limit: u64,
        bytes: usize,
    ) -> Option<Fill> {
        if self.closed || bytes == 0 || self.held_bytes + bytes as u64 > limit {
            return None;
        }
        // The table is one allocation of whole pages, and that is what it takes of the budget.
        let pinned = match account.reserve(TIER_CLASS, page_rounded(bytes as u64)) {
            Ok(pinned) => pinned,
            Err(refused) => {
                if !self.refused {
                    self.refused = true;
                    eprintln!(
                        "host tier: held {} MiB, a table refused: {refused}; its matrices are \
                         read through the ring",
                        self.held_bytes >> 20
                    );
                }
                return None;
            }
        };
        // SAFETY: the memory is read only after every byte of it is written (a table is inserted
        // once its fill has read every expert).
        let allocated = unsafe { context.alloc_pinned::<u8>(bytes) };
        let Ok(mut memory) = allocated else {
            self.closed = true;
            return None;
        };
        let Ok(base) = memory.as_mut_ptr() else {
            self.closed = true;
            return None;
        };
        Some(Fill {
            memory,
            pinned,
            base,
        })
    }

    /// Adds a table whose fill has read every expert.
    pub(super) fn insert(
        &mut self,
        table: TensorResourceId,
        fill: Fill,
        experts: u64,
        expert_bytes: usize,
    ) {
        self.held_bytes += experts * expert_bytes as u64;
        let previous = self.tables.insert(
            table,
            TierTable {
                _memory: fill.memory,
                _pinned: fill.pinned,
                base: fill.base,
                expert_bytes,
                experts,
                through: self.held_bytes,
            },
        );
        if let Some(old) = previous {
            self.held_bytes -= old.experts * old.expert_bytes as u64;
        }
    }

    /// Drops `table` (it was rewritten).
    pub(super) fn forget_table(&mut self, table: &TensorResourceId) {
        if let Some(old) = self.tables.remove(table) {
            self.held_bytes -= old.experts * old.expert_bytes as u64;
        }
    }

    /// Matrices held and the bytes they take.
    pub(super) fn resident(&self) -> (u64, u64) {
        (
            self.tables.values().map(|held| held.experts).sum(),
            self.held_bytes,
        )
    }

    /// Bytes of page-locked memory allocated (the tables held).
    pub(super) fn allocated(&self) -> u64 {
        self.held_bytes
    }
}

/// The bytes one Device's tier may take when `requested` are asked for, its Provider having
/// `devices` Devices: no more than their part of a share of the memory the process may use (the
/// container's limit when there is one, else the host's).
pub(super) fn safe_limit(requested: u64, devices: usize) -> u64 {
    let (host, container) = memory();
    share_of(requested, host, container, devices)
}

/// What [`safe_limit`] cuts a tier to, for the load line.
pub(crate) fn tier_limit_text(devices: usize) -> String {
    let (host, container) = memory();
    let devices = devices.max(1);
    match share_of(u64::MAX, host, container, devices) {
        u64::MAX => "the size asked (the memory size is unknown)".to_owned(),
        limit => format!(
            "{} MiB ({:.0} % of {} MiB{})",
            limit >> 20,
            MEMORY_SHARE * 100.0,
            limited(host, container).unwrap_or(0) >> 20,
            if devices > 1 {
                format!(", shared by {devices} Devices")
            } else {
                String::new()
            }
        ),
    }
}

/// The host's memory and the container's limit, read once.
fn memory() -> (Option<u64>, Option<u64>) {
    static MEMORY: OnceLock<(Option<u64>, Option<u64>)> = OnceLock::new();
    *MEMORY.get_or_init(|| {
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok();
        let host = meminfo.as_deref().and_then(|text| {
            text.lines()
                .find_map(|line| line.strip_prefix("MemTotal:"))
                .and_then(|rest| {
                    rest.trim()
                        .trim_end_matches("kB")
                        .trim()
                        .parse::<u64>()
                        .ok()
                })
                .map(|kib| kib * 1024)
        });
        let container = [
            "/sys/fs/cgroup/memory.max",
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
        ]
        .iter()
        .find_map(|path| {
            std::fs::read_to_string(path)
                .ok()?
                .trim()
                .parse::<u64>()
                .ok()
        });
        (host, container)
    })
}

/// The smaller of the host's memory and the container's limit, when either is known.
fn limited(host: Option<u64>, container: Option<u64>) -> Option<u64> {
    match (host, container) {
        (Some(host), Some(container)) => Some(host.min(container)),
        (Some(bytes), None) | (None, Some(bytes)) => Some(bytes),
        (None, None) => None,
    }
}

fn share_of(requested: u64, host: Option<u64>, container: Option<u64>, devices: usize) -> u64 {
    let Some(memory) = limited(host, container) else {
        return requested;
    };
    requested.min((memory as f64 * MEMORY_SHARE) as u64 / devices.max(1) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tier_takes_a_share_of_the_smaller_of_the_hosts_and_the_containers_memory() {
        let gib = 1u64 << 30;
        assert_eq!(
            share_of(100 * gib, Some(31 * gib), None, 1),
            (31.0 * 0.6 * gib as f64) as u64
        );
        assert_eq!(
            share_of(100 * gib, Some(31 * gib), Some(16 * gib), 1),
            (16.0 * 0.6 * gib as f64) as u64
        );
        assert_eq!(share_of(4 * gib, Some(31 * gib), None, 1), 4 * gib);
        assert_eq!(share_of(4 * gib, None, None, 1), 4 * gib);
    }

    /// Round 32 (`govern-provider-tuning-and-host-memory`, task 3.5): two Devices each asking
    /// for a 12 GiB tier in a 24 GiB container were each cut to 60 % of it, 28.8 GiB together,
    /// more than the container. They now share the 60 %: 7.2 GiB each, 14.4 together, what one
    /// tier could take. One Device keeps today's limit, and nothing is cut when the memory size
    /// is unknown.
    #[test]
    fn the_devices_tiers_share_the_share_one_tier_could_take() {
        let gib = 1u64 << 30;
        let container = Some(24 * gib);
        let host = Some(31 * gib);
        let alone = (24.0 * 0.6 * gib as f64) as u64;
        assert_eq!(share_of(12 * gib, host, container, 1), 12 * gib);
        assert_eq!(share_of(100 * gib, host, container, 1), alone);
        let each = share_of(12 * gib, host, container, 2);
        assert_eq!(each, alone / 2);
        assert!(2 * each <= alone && 2 * each < 24 * gib);
        // A tier asked within its part is not cut.
        assert_eq!(share_of(4 * gib, host, container, 2), 4 * gib);
        assert_eq!(share_of(12 * gib, None, None, 2), 12 * gib);
        // Zero Devices counts as one.
        assert_eq!(share_of(100 * gib, host, container, 0), alone);
    }

    #[test]
    fn an_empty_tier_holds_nothing() {
        let tier = HostTier::default();
        let table = TensorResourceId::new("model.layers.0.gate");
        assert_eq!(tier.resident(), (0, 0));
        assert_eq!(tier.allocated(), 0);
        assert!(!tier.has_table(&table) && !tier.holds(&table, 0, u64::MAX));
        assert!(tier.expert(&table, 0).is_none());
    }
}
