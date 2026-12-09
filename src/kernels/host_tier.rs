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
//! The tier also carries the [`DecodePool`], for the matrices a decode step reads out of the
//! tables the tier does not hold.
//!
//! The memory is one page-locked allocation a table, never freed before the cache is dropped; the
//! limit is what the caller asks for (`MAGNETAR_CUDA_EXPERT_HOST_TIER_MIB`, or `set_host_tier_mib`),
//! cut to a share of the host's (or the container's) memory so that the page-locked bytes cannot
//! take what the process and the page cache need.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use cudarc::driver::{CudaContext, PinnedHostSlice};
use magnetar_core::TensorResourceId;

/// The share of the host's memory the tier may take at most.
const MEMORY_SHARE: f64 = 0.6;

/// One table of the tier.
struct TierTable {
    /// Owns the page-locked allocation; `base` points into it.
    _memory: PinnedHostSlice<u8>,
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
    /// The matrices the decode steps read out of the tables the tier does not hold.
    pool: DecodePool,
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
        let Some(held) = self.tables.get(table).filter(|held| expert < held.experts) else {
            return self.pool.expert(table, expert);
        };
        // SAFETY: the table was inserted after its fill, within its allocation, and is never
        // written again.
        Some(unsafe {
            std::slice::from_raw_parts(
                held.base.add(expert as usize * held.expert_bytes),
                held.expert_bytes,
            )
        })
    }

    /// Room for a table of `bytes`, when the tier would stay under `limit` bytes and has not
    /// failed an allocation; `None` otherwise (the table's matrices are read into staging
    /// buffers as before).
    pub(super) fn allocate(
        &mut self,
        context: &Arc<CudaContext>,
        limit: u64,
        bytes: usize,
    ) -> Option<Fill> {
        if self.closed || bytes == 0 || self.held_bytes + bytes as u64 > limit {
            return None;
        }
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
        Some(Fill { memory, base })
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
        self.pool.forget_table(table);
    }

    /// Allocates the decode pool's page-locked memory, once, `limit` bytes of it (a later, larger
    /// limit does not grow it). A failed allocation closes the pool.
    pub(super) fn pool_prepare(&mut self, context: &Arc<CudaContext>, limit: u64) {
        self.pool.prepare(context, limit);
    }

    /// What the decode pool does with a decode step's miss on (`table`, `expert`) of `bytes`.
    pub(super) fn pool_slot(
        &mut self,
        table: &TensorResourceId,
        expert: u64,
        bytes: usize,
        limit: u64,
    ) -> PoolSlot {
        self.pool.slot(table, expert, bytes, limit)
    }

    /// Where the pool reads (`table`, `expert`)'s bytes to, after [`PoolSlot::Admit`].
    pub(super) fn pool_address(&self, table: &TensorResourceId, expert: u64) -> Option<*mut u8> {
        self.pool.address(table, expert)
    }

    /// Takes back the matrices of a group that did not finish loading.
    pub(super) fn pool_forget(&mut self, keys: &[(TensorResourceId, u64)]) {
        self.pool.forget(keys);
    }

    /// Matrices the pool holds, the bytes they take, and the page-locked bytes allocated.
    pub(super) fn pool_resident(&self) -> (u64, u64, u64) {
        self.pool.resident()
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

/// What the pool does with a decode step's miss.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum PoolSlot {
    /// The pool holds the matrix: only the copy to the Device is left.
    Hit,
    /// The pool made room for the matrix: the read goes into it (the address is
    /// [`HostTier::pool_address`]), and a later miss on it is a [`PoolSlot::Hit`].
    Admit,
    /// The pool takes nothing of it: it is full, off, or its memory is not there.
    /// `reread` is whether an earlier decode miss had already read this matrix from the files:
    /// what a pool with no limit would have served.
    Skip { reread: bool },
}

/// The room of the pool, without its memory: where each matrix goes in `capacity` bytes. The
/// matrices go one after the other, never freed (the pool, like the tier, never evicts: a
/// matrix a decode step read once is read again when its expert comes back, whatever the arena
/// did in between).
#[derive(Default)]
struct Slots {
    capacity: usize,
    next: usize,
    held: HashMap<(TensorResourceId, u64), (usize, usize)>,
    /// The matrices a decode step has read from the files, held or not.
    seen: HashSet<(TensorResourceId, u64)>,
}

/// Matrices start on a multiple of this many bytes, so that each copy to the Device starts on a
/// line.
const SLOT_ALIGNMENT: usize = 256;

impl Slots {
    fn slot(
        &mut self,
        table: &TensorResourceId,
        expert: u64,
        bytes: usize,
        limit: u64,
    ) -> PoolSlot {
        let key = (table.clone(), expert);
        if let Some(&(_, held)) = self.held.get(&key) {
            // A table's matrices are all of one size; a different one means the table was
            // rewritten, and the pool's copy is stale.
            if held == bytes {
                return PoolSlot::Hit;
            }
            self.held.remove(&key);
        }
        let reread = !self.seen.insert(key.clone());
        let end = self
            .next
            .saturating_add(bytes.div_ceil(SLOT_ALIGNMENT) * SLOT_ALIGNMENT);
        if bytes > 0 && end as u64 <= limit.min(self.capacity as u64) {
            self.held.insert(key, (self.next, bytes));
            self.next = end;
            return PoolSlot::Admit;
        }
        PoolSlot::Skip { reread }
    }

    fn offset(&self, table: &TensorResourceId, expert: u64) -> Option<(usize, usize)> {
        self.held.get(&(table.clone(), expert)).copied()
    }

    fn forget(&mut self, keys: &[(TensorResourceId, u64)]) {
        for key in keys {
            self.held.remove(key);
        }
    }

    fn forget_table(&mut self, table: &TensorResourceId) {
        self.held.retain(|(held, _), _| held != table);
        self.seen.retain(|(seen, _)| seen != table);
    }
}

/// Page-locked host memory for single matrices (`MAGNETAR_CUDA_EXPERT_DECODE_POOL_MIB`): the
/// matrices a decode step reads from the files out of the tables the tier does not hold.
///
/// A decode step's misses on those tables are a few matrices a layer (135.7 a step in run
/// 48342116077, 66 MB, 9.1 ms of a 56 ms step: the page cache's copy into a staging buffer, at the
/// memory's own pace, three threads), while a matrix the tier holds costs the host nothing, its
/// copy to the Device is queued from page-locked memory. The pool keeps the matrices of the first
/// of those reads, up to its limit, and serves their next misses the same way.
///
/// Only a decode step admits (a prompt reads whole tables, which is the tier's), and what a
/// prompt's fill takes into the tier is served from the tier first. One allocation, made by the
/// first prompt or decode step that asks, never freed before the cache is dropped.
pub(super) struct DecodePool {
    /// Owns the allocation; `base` points into it.
    memory: Option<PinnedHostSlice<u8>>,
    base: *mut u8,
    slots: Slots,
    /// A page-locked allocation failed: the pool takes nothing.
    closed: bool,
}

impl Default for DecodePool {
    fn default() -> Self {
        Self {
            memory: None,
            base: std::ptr::null_mut(),
            slots: Slots::default(),
            closed: false,
        }
    }
}

// SAFETY: `base` points into `memory`, which is `Send` and `Sync`; a matrix is read (copied to the
// Device) only after the read that fills it has ended, and never written again.
unsafe impl Send for DecodePool {}

impl DecodePool {
    fn prepare(&mut self, context: &Arc<CudaContext>, limit: u64) {
        if self.memory.is_some() || self.closed || limit == 0 {
            return;
        }
        // SAFETY: a matrix is read only after the read that fills it has written its bytes.
        let Ok(mut memory) = (unsafe { context.alloc_pinned::<u8>(limit as usize) }) else {
            self.closed = true;
            return;
        };
        let Ok(base) = memory.as_mut_ptr() else {
            self.closed = true;
            return;
        };
        self.slots.capacity = limit as usize;
        self.base = base;
        self.memory = Some(memory);
    }

    fn slot(
        &mut self,
        table: &TensorResourceId,
        expert: u64,
        bytes: usize,
        limit: u64,
    ) -> PoolSlot {
        if self.memory.is_none() || limit == 0 {
            return PoolSlot::Skip { reread: false };
        }
        self.slots.slot(table, expert, bytes, limit)
    }

    fn address(&self, table: &TensorResourceId, expert: u64) -> Option<*mut u8> {
        let (offset, _) = self.slots.offset(table, expert)?;
        // SAFETY: the offset is within the allocation, which `memory` keeps.
        (!self.base.is_null()).then(|| unsafe { self.base.add(offset) })
    }

    fn expert(&self, table: &TensorResourceId, expert: u64) -> Option<&[u8]> {
        let (offset, bytes) = self.slots.offset(table, expert)?;
        if self.base.is_null() {
            return None;
        }
        // SAFETY: the matrix was reserved within the allocation, and its read has ended before
        // anything asks for its bytes.
        Some(unsafe { std::slice::from_raw_parts(self.base.add(offset), bytes) })
    }

    fn forget(&mut self, keys: &[(TensorResourceId, u64)]) {
        self.slots.forget(keys);
    }

    fn forget_table(&mut self, table: &TensorResourceId) {
        self.slots.forget_table(table);
    }

    fn resident(&self) -> (u64, u64, u64) {
        (
            self.slots.held.len() as u64,
            self.slots.next as u64,
            self.memory
                .as_ref()
                .map_or(0, |_| self.slots.capacity as u64),
        )
    }
}

/// The bytes the tier may take when `requested` are asked for: no more than a share of the
/// memory the process may use (the container's limit when there is one, else the host's).
pub(super) fn safe_limit(requested: u64) -> u64 {
    static MEMORY: OnceLock<(Option<u64>, Option<u64>)> = OnceLock::new();
    let &(host, container) = MEMORY.get_or_init(|| {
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
    });
    share_of(requested, host, container)
}

fn share_of(requested: u64, host: Option<u64>, container: Option<u64>) -> u64 {
    let memory = match (host, container) {
        (Some(host), Some(container)) => host.min(container),
        (Some(bytes), None) | (None, Some(bytes)) => bytes,
        (None, None) => return requested,
    };
    requested.min((memory as f64 * MEMORY_SHARE) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tier_takes_a_share_of_the_smaller_of_the_hosts_and_the_containers_memory() {
        let gib = 1u64 << 30;
        assert_eq!(
            share_of(100 * gib, Some(31 * gib), None),
            (31.0 * 0.6 * gib as f64) as u64
        );
        assert_eq!(
            share_of(100 * gib, Some(31 * gib), Some(16 * gib)),
            (16.0 * 0.6 * gib as f64) as u64
        );
        assert_eq!(share_of(4 * gib, Some(31 * gib), None), 4 * gib);
        assert_eq!(share_of(4 * gib, None, None), 4 * gib);
    }

    fn table(name: &str) -> TensorResourceId {
        TensorResourceId::new(name.to_string())
    }

    #[test]
    fn the_pool_admits_a_matrix_once_and_then_serves_it() {
        let mut slots = Slots {
            capacity: 4096,
            ..Slots::default()
        };
        let layer = table("layer0.down");
        assert_eq!(slots.slot(&layer, 7, 1000, 4096), PoolSlot::Admit);
        assert_eq!(slots.slot(&layer, 7, 1000, 4096), PoolSlot::Hit);
        let (offset, bytes) = slots.offset(&layer, 7).expect("held");
        assert_eq!((offset, bytes), (0, 1000));
        // The next matrix starts on a line.
        assert_eq!(slots.slot(&layer, 8, 1000, 4096), PoolSlot::Admit);
        assert_eq!(slots.offset(&layer, 8), Some((1024, 1000)));
    }

    #[test]
    fn a_full_pool_takes_nothing_more_and_counts_what_it_read_again() {
        let mut slots = Slots {
            capacity: 2048,
            ..Slots::default()
        };
        let layer = table("layer1.up");
        assert_eq!(slots.slot(&layer, 0, 1024, 2048), PoolSlot::Admit);
        assert_eq!(slots.slot(&layer, 1, 1024, 2048), PoolSlot::Admit);
        // Full: a new matrix is skipped, its first read is not a re-read, its second is.
        assert_eq!(
            slots.slot(&layer, 2, 1024, 2048),
            PoolSlot::Skip { reread: false }
        );
        assert_eq!(
            slots.slot(&layer, 2, 1024, 2048),
            PoolSlot::Skip { reread: true }
        );
        // What it holds is still served.
        assert_eq!(slots.slot(&layer, 0, 1024, 2048), PoolSlot::Hit);
    }

    #[test]
    fn the_limit_cuts_the_pool_below_its_allocation() {
        let mut slots = Slots {
            capacity: 8192,
            ..Slots::default()
        };
        let layer = table("layer2.gate");
        assert_eq!(slots.slot(&layer, 0, 1024, 1024), PoolSlot::Admit);
        assert_eq!(
            slots.slot(&layer, 1, 1024, 1024),
            PoolSlot::Skip { reread: false },
            "a limit of 1 KiB leaves the rest of the allocation unused"
        );
    }

    #[test]
    fn a_rewritten_table_and_a_failed_group_are_forgotten() {
        let mut slots = Slots {
            capacity: 4096,
            ..Slots::default()
        };
        let (kept, rewritten) = (table("layer3.up"), table("layer3.down"));
        assert_eq!(slots.slot(&kept, 0, 512, 4096), PoolSlot::Admit);
        assert_eq!(slots.slot(&rewritten, 0, 512, 4096), PoolSlot::Admit);
        assert_eq!(slots.slot(&rewritten, 1, 512, 4096), PoolSlot::Admit);
        slots.forget_table(&rewritten);
        assert!(slots.offset(&rewritten, 0).is_none() && slots.offset(&kept, 0).is_some());
        slots.forget(&[(kept.clone(), 0)]);
        assert!(slots.offset(&kept, 0).is_none());
    }

    #[test]
    fn a_matrix_of_another_size_is_not_served_from_a_stale_copy() {
        let mut slots = Slots {
            capacity: 4096,
            ..Slots::default()
        };
        let layer = table("layer4.up");
        assert_eq!(slots.slot(&layer, 0, 512, 4096), PoolSlot::Admit);
        assert_eq!(
            slots.slot(&layer, 0, 1024, 4096),
            PoolSlot::Admit,
            "the table changed: the old copy is dropped and the matrix admitted again"
        );
        assert_eq!(slots.offset(&layer, 0).map(|(_, bytes)| bytes), Some(1024));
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
