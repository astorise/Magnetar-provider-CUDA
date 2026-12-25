//! `moe-experts` over expert tables (`support-qwen38-flash-next`, design
//! D11 and task 4.2): the Qwen3.8-Flash-Next export has 24,576 experts of 1.2
//! to 1.5 MB, 35 GB that no Device holds. The Runtime hands the Provider an
//! [`ExpertTable`] over the artifact's mapped bytes for each projection of a
//! layer; this module routes a step's tokens (the shared semantics, on the
//! host, from the router's logits), keeps the experts it reads in a
//! [`ExpertCache`] of the Device's free memory (the least recently used
//! leaves first) and computes each chosen expert on its group of tokens with
//! the packed matmul Kernels.
//!
//! The first form: a missing expert is read from its table, expanded and
//! uploaded as one packed weight per projection, and an expert is three
//! launches and a gather and a scatter. The cache and its hit rate are what
//! the later forms (slots reused in place, copies on their own stream, a
//! grouped Kernel) are measured against.

use std::collections::{BTreeMap, HashMap};

use cudarc::driver::{LaunchConfig, PushKernelArg};
use magnetar_core::TensorResourceId;
use magnetar_provider_api::operator_semantics::{MoeRouting, moe_route};
use magnetar_provider_api::{ExpertTable, HostTensor};

use super::expert_arena::{
    CapturedLayer, CapturedStep, Class, ClassSpec, ExpertArena, Job, Load, RoutedLayer, StepLayer,
    WAVE, classify, groupable,
};
use super::expert_seed::{
    ExpertSeed, LayerClasses, LayerTables, SeedReport, ranking_fits, select_by_rank,
};
use super::host_tier::HostTier;
use super::{CudaDeviceBuffer, CudaKernels, HostSignal};
use crate::error::{CudaError, CudaErrorCode};

/// The Device memory a cache leaves free, at least, for the activations, the
/// KV history and the allocator: a tenth of the Device's memory or this.
const MIN_RESERVE_BYTES: u64 = 2 << 30;

/// The least a release gives back: 512 MiB.
const MIN_RELEASE_BYTES: u64 = 512 << 20;

/// What the arena leaves free of the Device when it is allocated: an eighth of the Device's memory,
/// 1 GiB at least. A decode step uses 0.5 GiB beside the arena. On the 12 GiB GPU runner (7.9 GiB
/// free once the model is loaded) an arena of 6.5 GiB instead of 5 took Strata's protocol's decode
/// from 76 to 67.5 ms a step, its misses from 194 to 145 MB a step (runs 47492773228 and
/// 47996832305).
const ARENA_RESERVE_FRACTION: u64 = 8;
const ARENA_MIN_RESERVE: u64 = 1 << 30;
/// What it leaves free once the Device ran out of memory with it allocated (a long prompt's
/// activations, the history of a long context): a fifth, 3 GiB at least. A prompt of 4K tokens
/// needs 2.5 GiB beside the model and the arena (run 48005905173: 2.36 GiB free at the lowest
/// with a 3 GiB arena of 7.9 free after the load).
const PRESSURED_RESERVE_FRACTION: u64 = 5;
const PRESSURED_MIN_RESERVE: u64 = 3 << 30;
/// Raw buffers in the arena's ring unless set (`ExpertCache::with_ring`, or the Device's
/// `expert_ring_slots`, which `MAGNETAR_CUDA_EXPERT_RING` overrides): four waves of misses in
/// flight, 96 MB of page-locked and of Device memory. With one wave (16) the host waited for the copy of the wave before it
/// (5.6 s of a 4K prompt's 17 s of reads); with 64 the prompt went from 35.1 to 32.8 s.
pub(crate) const DEFAULT_RING: usize = 64;

/// The ring's slot count when no cache sets it (`ExpertCache::with_ring`), and what set it:
/// the Device's tuning value (`expert_ring_slots`, [`crate::tuning`]; `MAGNETAR_CUDA_EXPERT_RING`
/// is its override). An unreadable text is the default, as it always was. For the arena and for
/// the load line of `govern-provider-tuning-and-host-memory` (P6), which reports the count the
/// arena takes (at least a wave).
pub(crate) fn expert_ring_setting(tuned: &crate::tuning::TunedValues) -> (usize, String) {
    (
        ring_slots_for(tuned.expert_ring_slots()),
        tuned.source(crate::tuning::EXPERT_RING_SLOTS),
    )
}

/// The slots the arena's ring takes for a tuning value: at least a wave.
pub(crate) fn ring_slots_for(tuned: u64) -> usize {
    usize::try_from(tuned).unwrap_or(usize::MAX).max(WAVE)
}
/// Experts whose misses the arena reads together (three matrices each, so
/// a group is at most one wave of its ring).
const ARENA_GROUP: usize = 5;
/// The most experts one token's grouped launch takes.
const GROUPED_EXPERTS: usize = super::expert_arena::GROUPED_MAX;

/// What the cache of expert matrices did, since it was created.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ExpertCacheStats {
    /// Matrices (one projection of one expert) found on the Device.
    pub hits: u64,
    /// Matrices read from their table and uploaded.
    pub misses: u64,
    /// Matrices dropped to make room.
    pub evictions: u64,
    /// Misses served by overwriting the memory of an evicted matrix of the
    /// same geometry in place: no allocation, no free.
    pub recycled: u64,
    /// The bytes of the files the misses read.
    pub bytes_read: u64,
    /// Matrices on the Device now, and the bytes they take there.
    pub resident: u64,
    pub resident_bytes: u64,
    /// The bytes the cache may take (zero until the first miss decides it).
    pub budget_bytes: u64,
    /// Experts computed, and the calls that computed them.
    pub experts_run: u64,
    pub calls: u64,
    /// Of the calls, those whose experts ran together in a few launches (one
    /// token, every expert resident).
    pub grouped_calls: u64,
    /// Of the grouped calls, those that launched the experts already on the Device before the
    /// host read the others' matrices.
    pub hits_first_calls: u64,
    /// Times the Device ran out of memory and the cache gave some back, and
    /// the bytes it gave.
    pub pressure_releases: u64,
    pub pressure_released_bytes: u64,
    /// Where the host spent its time in these calls, in seconds: routing
    /// (the logits' download, the shared routing, the hints), reading the
    /// missing matrices out of their tables, expanding and uploading them,
    /// and launching the experts' Kernels (the Device's own time shows at the
    /// next synchronization, or at the node's end under
    /// `MAGNETAR_CUDA_SYNC_NODES=1`).
    pub route_seconds: f64,
    pub read_seconds: f64,
    /// Of the arena's misses (`read_seconds` holds them): what the host
    /// waited for an earlier copy to free its staging buffer, and what it
    /// spent reading the artifact's bytes into it.
    pub wait_seconds: f64,
    pub file_seconds: f64,
    pub upload_seconds: f64,
    pub launch_seconds: f64,
    /// Matrices a prompt's layer loaded before its router had answered
    /// ([`ExpertCache::preload_layer`]; they are also counted in `misses`, and in
    /// `bytes_read`), the host's seconds in those loads (while it waited for the router's
    /// logits, so not part of the node's own time), and the seconds the node then still waited
    /// for them after the logits had arrived.
    pub preloaded: u64,
    pub preload_seconds: f64,
    pub preload_late_seconds: f64,
    /// The tables a prompt's `moe-experts` hinted whole to the loader (every expert of them),
    /// and the calls where it held the hint back because the prompt used too few of the experts
    /// ([`super::LookAhead`]).
    pub look_ahead_tables: u64,
    pub look_ahead_held_back: u64,
    /// Misses the host tier served without a read of the files, and misses whose read went into a
    /// new slot of the tier ([`super::host_tier`]); both are also counted in `misses`.
    pub tier_hits: u64,
    pub tier_admitted: u64,
    /// Matrices the host tier holds now, the bytes they take, and the page-locked bytes it has
    /// allocated.
    pub tier_resident: u64,
    pub tier_resident_bytes: u64,
    pub tier_allocated_bytes: u64,
    /// Matrices a seeding admitted by rank ([`ExpertCache::seed_by_rank`]; they are also counted
    /// in `misses` and in `bytes_read`), and the host's seconds in it.
    pub seeded: u64,
    pub seed_seconds: f64,
}

struct Entry {
    buffer: CudaDeviceBuffer,
    bytes: u64,
    last_use: u64,
    /// `None` for a matrix kept dequantized (a format with no Kernel).
    class: Option<(
        magnetar_provider_api::packed_weight::PackedWeightFormat,
        u64,
        u64,
    )>,
}

/// The expert matrices on the Device, keyed by (table, expert).
#[derive(Default)]
pub struct ExpertCache {
    entries: HashMap<(TensorResourceId, u64), Entry>,
    /// The bytes the entries take on the Device.
    held: u64,
    /// The arena the matrices of the formats it holds live in, planned from
    /// every table the Provider holds, allocated at the first miss.
    plan: Option<Vec<ClassSpec>>,
    /// The arena's size, when it is not the Device's free memory.
    arena_budget: Option<u64>,
    arena: Option<ExpertArena>,
    /// The host tier of an arena given back to the Device: page-locked memory kept for the next
    /// arena.
    kept_tier: Option<HostTier>,
    /// The host tier's size in bytes when this cache fixes it (`Self::with_host_tier`), over the
    /// option's.
    host_tier: Option<u64>,
    arena_failed: bool,
    /// The Device ran out of memory with the arena allocated, and the arena was given back
    /// ([`Self::release_arena`]): it is allocated again with the larger reserve.
    arena_pressured: bool,
    /// One token's experts one launch each (`arena_experts_decode`) is the
    /// default; set for a comparison with the expert-by-expert path.
    per_expert: bool,
    /// Whether one token's grouped experts launch the resident ones first (`Some`), or after
    /// every read, in the router's order (`Some(false)`); `None` follows
    /// the Device's `hits_first` value (`MAGNETAR_CUDA_HITS_FIRST` overrides it; off by default).
    hits_first: Option<bool>,
    tick: u64,
    /// The first tick of the latest `moe-experts` call: what that call's Kernels may still be
    /// reading on the Device when the next layer is preloaded, so what that load may not evict.
    call_start_tick: u64,
    /// The experts the latest `moe-experts` call routed at least one token to, of one table:
    /// the share of a layer's experts its prompt uses, which the next layer's hint is decided on.
    last_selected: u64,
    budget: Option<u64>,
    stats: ExpertCacheStats,
    /// Raw buffers in the arena's ring (the Device's `expert_ring_slots` when not set here, 64 by
    /// default).
    ring: Option<usize>,
    /// What the routed layers queued on the stream work in, shared by all of them (they run in
    /// order), kept between calls: allocated by the first, for one layer's shape.
    routed: Option<RoutedWorkspace>,
}

/// The buffers the queued routed layers share, and the shape they were allocated for.
struct RoutedWorkspace {
    top_k: u64,
    dims: [u64; 2],
    layer: RoutedLayer,
}

impl ExpertCache {
    /// This cache, whose arena's ring (the misses the host reads, copies and has unpacked
    /// before it waits for the Device) has `buffers` raw buffers, at least one wave of 16.
    pub fn with_ring(mut self, buffers: usize) -> Self {
        self.ring = Some(buffers);
        self
    }

    /// This cache, whose arena keeps the first matrices it reads in up to `bytes` of page-locked
    /// host memory ([`super::host_tier`]), whatever the option says (zero: no tier).
    pub fn with_host_tier(mut self, bytes: u64) -> Self {
        self.host_tier = Some(bytes);
        self
    }

    /// A cache whose arena (for the formats it holds) is `bytes` large.
    pub fn with_arena_budget(bytes: u64) -> Self {
        Self {
            arena_budget: Some(bytes),
            ..Self::default()
        }
    }

    /// This cache, whose one-token grouped launch sends the experts already on the Device first
    /// (`true`) or waits for every read and runs them in the router's order (`false`), whatever
    /// the Device's `hits_first` value (`MAGNETAR_CUDA_HITS_FIRST` overrides it) says.
    pub fn hits_first(mut self, on: bool) -> Self {
        self.hits_first = Some(on);
        self
    }

    /// This cache, running every expert on its own (a comparison with the
    /// grouped decode path).
    pub fn per_expert(mut self) -> Self {
        self.per_expert = true;
        self
    }

    /// A cache that may take `bytes` of the Device, whatever is free.
    pub fn with_budget(bytes: u64) -> Self {
        Self {
            budget: Some(bytes),
            ..Self::default()
        }
    }

    /// Matrices in the arena's slots now (the arena's own count of
    /// [`ExpertCacheStats::resident`]).
    pub fn arena_resident(&self) -> u64 {
        self.arena.as_ref().map_or(0, ExpertArena::resident)
    }

    /// The Device bytes this cache gives back when the Device runs out of memory: the arena's
    /// ([`Self::release_arena`]) and the matrices held outside it ([`Self::release`], which the
    /// last step of the relief repeats until none is left). Both are allocations of the Device's
    /// pool, so the pool counts them as used: they are not part of what it holds idle.
    pub fn releasable_bytes(&self) -> u64 {
        self.held
            .saturating_add(self.arena.as_ref().map_or(0, |arena| arena.bytes))
    }

    pub fn stats(&self) -> ExpertCacheStats {
        let (tier_resident, tier_resident_bytes, tier_allocated_bytes) = self
            .arena
            .as_ref()
            .map_or((0, 0, 0), ExpertArena::tier_resident);
        ExpertCacheStats {
            tier_resident,
            tier_resident_bytes,
            tier_allocated_bytes,
            resident: self.entries.len() as u64
                + self.arena.as_ref().map_or(0, ExpertArena::resident),
            resident_bytes: self.held + self.arena.as_ref().map_or(0, |arena| arena.bytes),
            budget_bytes: self.budget.unwrap_or(0),
            ..self.stats
        }
    }

    /// Gives memory back to the Device: drops the least recently used
    /// matrices until `at_least` bytes (and a quarter of the cache, and
    /// [`MIN_RELEASE_BYTES`]) are gone, or the cache is empty, and lowers the
    /// budget to what is left, so the cache does not grow back into the
    /// memory something else needs (a model's weights uploaded layer by layer
    /// after the first miss decided the budget). The bytes released.
    pub fn release(&mut self, at_least: u64, device: &str) -> u64 {
        let wanted = at_least
            .max(self.resident_bytes() / 4)
            .max(MIN_RELEASE_BYTES);
        let mut released = 0;
        while released < wanted {
            let Some(victim) = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_use)
                .map(|(key, _)| key.clone())
            else {
                break;
            };
            if let Some(entry) = self.entries.remove(&victim) {
                released += entry.bytes;
                self.held -= entry.bytes;
                self.stats.evictions += 1;
            }
        }
        if released > 0 {
            let left = self.resident_bytes();
            self.budget = Some(self.budget.unwrap_or(left).min(left));
            self.stats.pressure_releases += 1;
            self.stats.pressure_released_bytes += released;
            eprintln!(
                "expert cache: the Device ran out of memory during {device}; released {:.0} MB, \
                 {:.0} MB left (budget now {:.0} MB)",
                released as f64 / 1e6,
                left as f64 / 1e6,
                left as f64 / 1e6
            );
        }
        released
    }

    /// Gives the whole arena back to the Device when it ran out of memory: its slots are dropped
    /// (the matrices in them are read again on their next use) and it is allocated again at the
    /// next lookup with the larger reserve ([`PRESSURED_RESERVE_FRACTION`]). The arena takes the
    /// memory that is free when the first expert is missed, less a small reserve, and a prompt's
    /// activations (or a long context's history) come after it. The bytes released.
    pub fn release_arena(&mut self, device: &str) -> u64 {
        let Some(arena) = self.arena.take() else {
            return 0;
        };
        let released = arena.bytes;
        arena.settle();
        let mut arena = arena;
        self.kept_tier = Some(arena.take_tier());
        drop(arena);
        self.arena_failed = false;
        self.arena_pressured = true;
        self.stats.pressure_releases += 1;
        self.stats.pressure_released_bytes += released;
        eprintln!(
            "expert arena: the Device ran out of memory during {device}; gave back {:.2} GiB, it \
             is allocated again with a larger reserve",
            released as f64 / (1u64 << 30) as f64
        );
        released
    }

    /// Forgets the counts, not the matrices.
    pub fn reset_stats(&mut self) {
        self.stats = ExpertCacheStats::default();
    }

    /// Drops every matrix of `table` (it was rewritten).
    pub fn forget_table(&mut self, table: &TensorResourceId) {
        self.entries.retain(|(id, _), _| id != table);
        self.held = self.entries.values().map(|entry| entry.bytes).sum();
        if let Some(arena) = &mut self.arena {
            arena.forget_table(table);
        }
    }

    /// Plans the arena from every table the Provider holds (once): which
    /// geometries there are and how many matrices of each. No table plans
    /// nothing: a ranking can be offered before any is loaded, and an empty
    /// plan would leave the tables loaded later without an arena.
    pub fn plan_arena<'a>(&mut self, tables: impl Iterator<Item = &'a ExpertTable>) {
        let mut tables = tables.peekable();
        if self.plan.is_some() || tables.peek().is_none() {
            return;
        }
        let mut specs: HashMap<Class, ClassSpec> = HashMap::new();
        for table in tables {
            if let Some((class, layout)) = classify(table) {
                specs
                    .entry(class)
                    .or_insert(ClassSpec {
                        class,
                        layout,
                        matrices: 0,
                    })
                    .matrices += table.experts();
            }
        }
        self.plan = Some(specs.into_values().collect());
    }

    /// The arena, allocated now if it is planned and not yet: all the free
    /// memory less a reserve of an eighth of the Device (1 GiB at least; a fifth and 3 GiB once
    /// the Device ran out of memory with the arena allocated), or
    /// the Device's `expert_cache_bytes` tuning value ([`crate::tuning`]; the variable
    /// `MAGNETAR_CUDA_EXPERT_CACHE_BYTES` when nothing is configured), which the larger reserve
    /// still limits after that.
    /// The cache that holds the matrices of the formats the arena does not is then limited to
    /// 1 GiB.
    fn arena(&mut self, kernels: &CudaKernels) -> Option<&mut ExpertArena> {
        if self.arena.is_none() && !self.arena_failed {
            let plan = self.plan.as_ref().filter(|plan| !plan.is_empty());
            match plan {
                None => self.arena_failed = true,
                Some(plan) => {
                    let fixed = self
                        .arena_budget
                        .or_else(|| kernels.tuned().expert_cache_bytes());
                    let free_of_reserve =
                        |fraction: u64, least: u64| match kernels.stream().context().mem_get_info()
                        {
                            Ok((free, total)) => {
                                let reserve = (total as u64 / fraction).max(least);
                                (free as u64).saturating_sub(reserve)
                            }
                            Err(_) => 0,
                        };
                    let budget = if self.arena_pressured {
                        let limit =
                            free_of_reserve(PRESSURED_RESERVE_FRACTION, PRESSURED_MIN_RESERVE);
                        fixed.map_or(limit, |bytes| bytes.min(limit))
                    } else {
                        fixed.unwrap_or_else(|| {
                            free_of_reserve(ARENA_RESERVE_FRACTION, ARENA_MIN_RESERVE)
                        })
                    };
                    let ring = self
                        .ring
                        .unwrap_or_else(|| expert_ring_setting(&kernels.tuned()).0);
                    match ExpertArena::new(kernels, plan, budget, ring) {
                        Ok(mut arena) => {
                            if let Some(tier) = self.kept_tier.take() {
                                arena.set_tier(tier);
                            }
                            arena.tier_limit = self.host_tier;
                            eprintln!(
                                "expert arena: {:.2} GiB for {} geometries (budget {:.2} GiB)",
                                arena.bytes as f64 / (1u64 << 30) as f64,
                                plan.len(),
                                budget as f64 / (1u64 << 30) as f64
                            );
                            self.arena = Some(arena);
                            self.budget = Some(1 << 30);
                        }
                        Err(error) => {
                            eprintln!("expert arena: not allocated ({error})");
                            self.arena_failed = true;
                        }
                    }
                }
            }
        }
        self.arena.as_mut()
    }

    fn resident_bytes(&self) -> u64 {
        self.held
    }

    /// Loads every expert of a layer onto the Device ahead of its router, while the host waits for
    /// the router's logits: the Device runs the nodes queued before them, and the arena reads the
    /// layer's experts out of the loader's buffers, copies them and unpacks them on its own
    /// stream. A prompt of thousands of tokens uses four experts in five of a layer, so the
    /// layer's own loop then finds them resident and only launches, where it read each group's
    /// misses itself while the Device waited (the experts' node of the 4K prompt: 4.7 s of compute
    /// in 9.2 s, run 48082938395). Nothing is evicted that the previous call's Kernels may still
    /// be reading, and the load is skipped when the arena cannot hold two layers' matrices of a
    /// class. Returns whether anything was loaded; the Kernels' stream waits for it at the start
    /// of the next [`CudaKernels::moe_experts_tables`] ([`Self::order_after_preload`]).
    pub fn preload_layer(
        &mut self,
        kernels: &CudaKernels,
        tables: [(&TensorResourceId, &ExpertTable); 3],
    ) -> Result<bool, CudaError> {
        let started = std::time::Instant::now();
        let [(gate_id, gate), (up_id, up), (down_id, down)] = tables;
        let (Some((gate_class, _)), Some((up_class, _)), Some((down_class, _))) =
            (classify(gate), classify(up), classify(down))
        else {
            return Ok(false);
        };
        let (hidden, intermediate) = (gate.stored_cols(), gate.rows_per_expert());
        if !kernels.int8_activations()
            || hidden % 32 != 0
            || intermediate % 32 != 0
            || kernels.is_capturing()
            || self.per_expert
        {
            return Ok(false);
        }
        let classes = [gate_class, up_class, down_class];
        if self.arena(kernels).is_none() {
            return Ok(false);
        }
        let experts = gate.experts();
        let wanted: Vec<Job<'_>> = {
            let arena = self.arena.as_ref().expect("the arena was just found");
            if !classes.iter().all(|class| arena.knows(class)) {
                return Ok(false);
            }
            // A layer's matrices of a class twice over: the previous call's, which stay, and
            // these.
            let fits = classes.iter().all(|class| {
                let per_layer = experts as usize * classes.iter().filter(|c| *c == class).count();
                arena.slots(class) >= 2 * per_layer
            });
            if !fits {
                return Ok(false);
            }
            (0..experts)
                .flat_map(|expert| {
                    [
                        (gate_id, gate, gate_class),
                        (up_id, up, up_class),
                        (down_id, down, down_class),
                    ]
                    .into_iter()
                    .filter(move |(id, _, _)| !arena.holds(id, expert))
                    .map(move |(id, table, class)| Job {
                        id,
                        table,
                        class,
                        expert,
                    })
                })
                .collect()
        };
        if wanted.is_empty() {
            return Ok(false);
        }
        self.tick += 1;
        let (now, protect_from) = (self.tick, self.call_start_tick);
        let arena = self.arena.as_mut().expect("the arena was just found");
        let found =
            match arena.ensure_all(kernels, &wanted, now, protect_from, false, Load::Background) {
                Ok(found) => found,
                // Every slot of a class belongs to what the previous call is running: nothing to
                // load ahead.
                Err(error) if error.code == CudaErrorCode::OutOfDeviceMemory => return Ok(false),
                Err(error) => return Err(error),
            };
        arena.mark_ready()?;
        self.stats.misses += found.misses;
        self.stats.hits += found.hits;
        self.stats.evictions += found.evictions;
        self.stats.bytes_read += found.bytes_read;
        self.stats.preloaded += found.misses;
        self.stats.tier_hits += found.tier_hits;
        self.stats.tier_admitted += found.tier_admitted;
        self.stats.preload_seconds += started.elapsed().as_secs_f64();
        Ok(true)
    }

    /// Admits the matrices of the pairs of `seed`, the hottest first, into the arena's free slots:
    /// a pair is three matrices (a layer's gate, up and down tables, `layers` keyed by the layer),
    /// taken while every class they need has room, so nothing is evicted and a class that fills
    /// up leaves the others to fill. The matrices are read and copied on the arena's own stream
    /// (`Load::Background`); the Kernels' stream waits for them at the start of the next
    /// `moe-experts` ([`Self::order_after_preload`]). It is a hint: what the arena holds after it
    /// changes no result. Returns what it admitted, or nothing when the arena cannot be planned
    /// or allocated, or the Device runs short of memory.
    pub fn seed_by_rank(
        &mut self,
        kernels: &CudaKernels,
        seed: &ExpertSeed,
        layers: &BTreeMap<u32, LayerTables>,
    ) -> Result<SeedReport, CudaError> {
        /// Jobs one `ensure_all` call takes: its reads go in waves, and what it holds is the
        /// call's own list.
        const CHUNK: usize = 1536;
        let started = std::time::Instant::now();
        // The arena serves the experts only when the activations are int8 and the layer's
        // widths are multiples of 32 (see `moe_experts_tables`): admitting what it would not
        // serve is a read for nothing.
        if self.per_expert
            || !kernels.int8_activations()
            || kernels.is_capturing()
            || self.arena(kernels).is_none()
        {
            return Ok(SeedReport::default());
        }
        let classes: BTreeMap<u32, LayerClasses> = layers
            .iter()
            .map(|(layer, tables)| {
                // A layer whose tables do not have the ranking's expert count is left out
                // (counted as unplanned): the offer is a hint, and a wrong one is dropped.
                let served = tables[0].1.stored_cols() % 32 == 0
                    && tables[0].1.rows_per_expert() % 32 == 0
                    && ranking_fits(seed, tables.each_ref().map(|table| table.1.experts()));
                let class = |table: &ExpertTable| {
                    classify(table).map(|(class, _)| class).filter(|_| served)
                };
                let found = [
                    class(&tables[0].1),
                    class(&tables[1].1),
                    class(&tables[2].1),
                ];
                let known = self.arena.as_ref().expect("the arena was just found");
                (
                    *layer,
                    found.map(|class| class.filter(|class| known.knows(class))),
                )
            })
            .collect();
        let (chosen, mut report) = {
            let arena = self.arena.as_ref().expect("the arena was just found");
            let mut free: HashMap<Class, usize> = classes
                .values()
                .flatten()
                .flatten()
                .map(|class| (*class, arena.free_slots(class)))
                .collect();
            select_by_rank(seed, &classes, &mut free, |layer, expert| {
                layers.get(&layer).map_or([false; 3], |tables| {
                    std::array::from_fn(|index| arena.holds(&tables[index].0, u64::from(expert)))
                })
            })
        };
        // The matrices a chosen pair is missing, each a job; the ones it holds need none.
        let jobs: Vec<Job<'_>> = chosen
            .iter()
            .flat_map(|(layer, expert, missing)| {
                let tables = &layers[layer];
                let classes = &classes[layer];
                (0..3)
                    .filter(move |index| missing[*index])
                    .map(move |index| Job {
                        id: &tables[index].0,
                        table: &tables[index].1,
                        class: classes[index].expect("a chosen pair has all three classes"),
                        expert: u64::from(*expert),
                    })
            })
            .collect();
        // Where each chosen pair's jobs end in `jobs`, to count the pairs a stop left unfinished.
        let ends: Vec<usize> = chosen
            .iter()
            .scan(0, |end, (_, _, missing)| {
                *end += missing.iter().filter(|missing| **missing).count();
                Some(*end)
            })
            .collect();
        let arena = self.arena.as_mut().expect("the arena was just found");
        let (mut done, mut failure) = (0, None);
        for chunk in jobs.chunks(CHUNK) {
            self.tick += 1;
            let found = match arena.ensure_all(
                kernels,
                chunk,
                self.tick,
                self.call_start_tick,
                false,
                Load::Background,
            ) {
                Ok(found) => found,
                Err(error) if error.code == CudaErrorCode::OutOfDeviceMemory => break,
                Err(error) => {
                    failure = Some(error);
                    break;
                }
            };
            done += chunk.len();
            self.stats.misses += found.misses;
            self.stats.hits += found.hits;
            self.stats.evictions += found.evictions;
            self.stats.bytes_read += found.bytes_read;
            self.stats.seeded += found.misses;
            self.stats.tier_hits += found.tier_hits;
            self.stats.tier_admitted += found.tier_admitted;
            report.matrices += found.misses;
            report.bytes_read += found.bytes_read;
        }
        // What the earlier chunks queued on the copy stream is resident whether or not a later
        // one failed: the Kernels must wait for it before they read a slot, so readiness is
        // recorded before the error is returned.
        let ready = arena.mark_ready();
        if let Some(error) = failure {
            return Err(error);
        }
        ready?;
        report.pairs = ends.iter().take_while(|end| **end <= done).count() as u64;
        report.seconds = started.elapsed().as_secs_f64();
        self.stats.seed_seconds += report.seconds;
        Ok(report)
    }

    /// Destroys the events the miss loads of captured layers retired. Call it when no captured
    /// layer is waiting for a load: destroying one while a layer's wait is pending does not
    /// return.
    pub fn reap_retired_events(&mut self) {
        if let Some(arena) = self.arena.as_mut() {
            arena.reap_events();
        }
    }

    /// Makes `kernels`' stream wait for what [`Self::preload_layer`] has queued, so no Kernel
    /// reads a slot before its matrix is unpacked in it.
    pub fn order_after_preload(&mut self, kernels: &CudaKernels) -> Result<(), CudaError> {
        if let Some(event) = self.arena.as_mut().and_then(ExpertArena::take_ready) {
            kernels.stream.wait(&event)?;
        }
        Ok(())
    }

    /// The experts the latest `moe-experts` call routed a token to, of one table.
    pub fn last_selected(&self) -> u64 {
        self.last_selected
    }

    /// Notes the tables a node's prompt hinted to the loader whole, and the hints it held back.
    pub fn note_look_ahead(&mut self, tables: u64, held_back: u64) {
        self.stats.look_ahead_tables += tables;
        self.stats.look_ahead_held_back += held_back;
    }

    /// Notes the seconds a node waited for a preload after the router's logits had arrived.
    pub fn note_preload_late(&mut self, seconds: f64) {
        self.stats.preload_late_seconds += seconds;
    }

    /// The bytes the cache may take: the Device's `expert_cache_bytes` tuning value
    /// (`MAGNETAR_CUDA_EXPERT_CACHE_BYTES` when nothing is configured), or
    /// what is free on the Device now less a reserve of a tenth of it (at
    /// least [`MIN_RESERVE_BYTES`]), decided once, at the first miss, when
    /// the model's own weights are on the Device.
    fn budget(&mut self, kernels: &CudaKernels) -> u64 {
        if let Some(budget) = self.budget {
            return budget;
        }
        let budget = match kernels.tuned().expert_cache_bytes() {
            Some(bytes) => bytes,
            None => match kernels.stream().context().mem_get_info() {
                Ok((free, total)) => {
                    let reserve = (total as u64 / 10).max(MIN_RESERVE_BYTES);
                    (free as u64).saturating_sub(reserve)
                }
                Err(_) => 0,
            },
        };
        self.budget = Some(budget);
        budget
    }

    /// Makes (`table`, `expert`)'s matrix resident, reading it from the
    /// table on a miss and dropping the least recently used matrices to stay
    /// within the budget, but never one used at or after `protect_from` (the
    /// matrices of the expert being run).
    fn ensure(
        &mut self,
        kernels: &CudaKernels,
        id: &TensorResourceId,
        table: &ExpertTable,
        expert: u64,
        protect_from: u64,
    ) -> Result<(), CudaError> {
        self.tick += 1;
        let key = (id.clone(), expert);
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_use = self.tick.max(protect_from);
            self.stats.hits += 1;
            return Ok(());
        }
        let started = std::time::Instant::now();
        let weight = table
            .expert(expert)
            .map_err(|reason| CudaError::new(CudaErrorCode::ShapeUnsupported, reason))?;
        self.stats.bytes_read += weight.bytes().len() as u64;
        self.stats.read_seconds += started.elapsed().as_secs_f64();
        let started = std::time::Instant::now();
        let result = self.admit(kernels, key, &weight, protect_from);
        self.stats.upload_seconds += started.elapsed().as_secs_f64();
        result
    }

    /// Puts `weight` (a missing matrix) on the Device: in the memory of the
    /// least recently used matrix of the same geometry when the budget has no
    /// room (overwritten in place: no allocation, no free, so the Device's
    /// allocation pool is not churned), else in new memory after dropping
    /// the least recently used matrices of any geometry down to the budget.
    fn admit(
        &mut self,
        kernels: &CudaKernels,
        key: (TensorResourceId, u64),
        weight: &magnetar_provider_api::packed_weight::PackedWeight,
        protect_from: u64,
    ) -> Result<(), CudaError> {
        let kernel_weight = super::kernel_weight(weight)?;
        let packed = !super::has_no_packed_kernels(kernel_weight.format());
        let class: Option<Class> = packed.then(|| {
            (
                kernel_weight.format(),
                kernel_weight.stored_rows(),
                kernel_weight.stored_cols(),
            )
        });
        // The Device bytes it will take: the blocks, their scales as f32.
        let block_bytes = kernel_weight.format().block_bytes();
        let estimate = if packed {
            let blocks = kernel_weight.bytes().len() as u64 / block_bytes;
            kernel_weight.bytes().len() as u64 + 2 * blocks
        } else {
            4 * kernel_weight.stored_rows() * kernel_weight.stored_cols()
        };
        let budget = self.budget(kernels);
        let least_recent = |entries: &HashMap<(TensorResourceId, u64), Entry>,
                            wanted: &dyn Fn(&Entry) -> bool| {
            entries
                .iter()
                .filter(|(_, entry)| entry.last_use < protect_from && wanted(entry))
                .min_by_key(|(_, entry)| entry.last_use)
                .map(|(key, _)| key.clone())
        };
        // No room: recycle the memory of the oldest matrix of this geometry.
        if self.held + estimate > budget
            && let Some(class) = class
            && let Some(victim) = least_recent(&self.entries, &|entry| entry.class == Some(class))
        {
            let mut entry = self.entries.remove(&victim).expect("found above");
            self.stats.evictions += 1;
            if kernels.overwrite_packed_weight(&mut entry.buffer, weight)? {
                self.stats.recycled += 1;
                self.stats.misses += 1;
                self.entries.insert(
                    key,
                    Entry {
                        last_use: self.tick.max(protect_from),
                        ..entry
                    },
                );
                return Ok(());
            }
            // Another layout than the arrays it was uploaded with: dropped.
            self.held -= entry.bytes;
        }
        // Still no room: drop the oldest matrices, whatever they are.
        while self.held + estimate > budget {
            let Some(victim) = least_recent(&self.entries, &|_| true) else {
                // Everything left is the expert being run's: over the budget
                // rather than a failure.
                break;
            };
            if let Some(entry) = self.entries.remove(&victim) {
                self.held -= entry.bytes;
                self.stats.evictions += 1;
            }
        }
        let buffer = match kernels.upload_packed_weight(weight) {
            Ok(buffer) => buffer,
            // A format with no Kernel here (`IQ1_M`): its values, dequantized
            // (eight times the bytes, for the few layers that use it).
            Err(error) if error.code == CudaErrorCode::DTypeUnsupported => {
                kernels.upload_weight(&weight.dequantize())?
            }
            Err(error) => return Err(error),
        };
        let bytes = match (&buffer.q8, buffer.compact_bits()) {
            (Some(packed), _) => packed.quants.len() as u64 + 4 * packed.scales.len() as u64,
            (None, Some(compact)) => 2 * compact.len() as u64,
            (None, None) => 4 * buffer.slice.len() as u64,
        };
        self.stats.misses += 1;
        self.held += bytes;
        self.entries.insert(
            key,
            Entry {
                buffer,
                bytes,
                last_use: self.tick.max(protect_from),
                class,
            },
        );
        Ok(())
    }

    fn matrix(&self, id: &TensorResourceId, expert: u64) -> Option<&CudaDeviceBuffer> {
        self.entries
            .get(&(id.clone(), expert))
            .map(|entry| &entry.buffer)
    }
}

fn shape_error(detail: impl Into<String>) -> CudaError {
    CudaError::new(CudaErrorCode::ShapeUnsupported, detail)
}

/// Rows from which the routing of a layer's tokens is split across threads: a prompt
/// of 4,032 tokens routes 4,032 rows of 512 experts a layer, 75 ms on one thread.
const ROUTE_PARALLEL_ROWS: usize = 256;

/// [`moe_route`] of each of `tokens` rows of `logits`, in token order. A long prompt's
/// rows are routed on several threads (each row's route is the same whoever computes it,
/// and the results are joined in order).
fn route_rows(
    logits: &[f32],
    tokens: usize,
    experts: usize,
    routing: MoeRouting,
) -> Vec<Vec<(usize, f32)>> {
    let route = |token: usize| {
        moe_route(
            &logits[token * experts..(token + 1) * experts],
            routing.top_k as usize,
            routing.normalize,
        )
    };
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZero::get)
        .min(8)
        .min(tokens / (ROUTE_PARALLEL_ROWS / 4));
    if tokens < ROUTE_PARALLEL_ROWS || threads < 2 {
        return (0..tokens).map(route).collect();
    }
    let per_thread = tokens.div_ceil(threads);
    std::thread::scope(|scope| {
        let route = &route;
        let handles: Vec<_> = (0..tokens)
            .step_by(per_thread)
            .map(|first| {
                scope.spawn(move || {
                    (first..(first + per_thread).min(tokens))
                        .map(route)
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|handle| handle.join().expect("a routing thread panicked"))
            .collect()
    })
}

/// A routed layer captured into a graph that waits for the host to serve its missed experts
/// ([`CudaKernels::capture_routed_layer`]), with the output it writes.
pub struct CapturedRoutedLayer {
    layer: CapturedLayer,
    output: CudaDeviceBuffer,
}

impl CapturedRoutedLayer {
    /// Queues the layer on the Kernels' stream.
    pub fn launch(&self) -> Result<(), CudaError> {
        self.layer.launch()
    }

    /// The layer's output, written by each launch.
    pub fn output(&self) -> &CudaDeviceBuffer {
        &self.output
    }

    /// The experts the router chose in the latest finished launch, and how many of them the arena
    /// held when the layer's second lookup ran (the places the grouped Kernels read).
    pub fn chosen_and_run(&self, kernels: &CudaKernels) -> Result<(Vec<i32>, usize), CudaError> {
        let report = self.layer.read(kernels)?;
        let run = report.placed.iter().filter(|&&at| at != u64::MAX).count();
        Ok((report.routed, run))
    }
}

/// What [`CudaKernels::enqueue_routed_layer`] did.
pub enum RoutedQueue {
    /// The layer is queued; this is its output.
    Queued(Box<CudaDeviceBuffer>),
    /// The forms do not allow the Device's routing: nothing was queued.
    Declined,
    /// The Device's slot tables of the layer are out of date: nothing was queued.
    StaleTables,
}

/// One layer of a captured step ([`CudaKernels::capture_routed_step`]): the activations and
/// logits it reads, which the caller overwrites in place between launches, and its three tables.
pub struct RoutedStepLayer<'a> {
    pub h: &'a CudaDeviceBuffer,
    pub logits: &'a CudaDeviceBuffer,
    pub tables: [(&'a TensorResourceId, &'a ExpertTable); 3],
}

/// Several routed layers captured into one graph that waits for the host at each of them
/// ([`CudaKernels::capture_routed_step`]), with the outputs they write.
pub struct CapturedRoutedStep {
    step: CapturedStep,
    outputs: Vec<CudaDeviceBuffer>,
}

impl CapturedRoutedStep {
    /// Queues the layers on the Kernels' stream.
    pub fn launch(&self) -> Result<(), CudaError> {
        self.step.launch()
    }

    /// The outputs of the layers, in the order they were captured, written by each launch.
    pub fn outputs(&self) -> &[CudaDeviceBuffer] {
        &self.outputs
    }
}

/// What [`CudaKernels::moe_experts_tables_routed`] ran and found, read back for the checks of
/// the first stage of the Device's routing (`explore-component-kernel-ir-and-device-routing`,
/// task 2.5).
pub struct RoutedExperts {
    /// The layer's output: the experts the arena held, weighted and added.
    pub output: CudaDeviceBuffer,
    /// The experts the Device's router chose, in its order, and their weights.
    pub routed: Vec<i32>,
    pub weights: Vec<f32>,
    /// The chosen experts the arena did not hold, in the router's order, with their weights:
    /// they added nothing to `output`.
    pub missing: Vec<(u64, f32)>,
    /// The quants offset in the arena of each position's gate matrix, in the order the grouped
    /// launch ran them (experts in index order, the missing and held-elsewhere ones left out),
    /// `u64::MAX` for a position that ran nothing.
    pub placed: Vec<u64>,
    /// Seconds the host spent queueing the layer's launches, the Device's own work apart.
    pub host_seconds: f64,
}

impl CudaKernels {
    /// One token's `moe-experts` over expert tables with the routing and the slots' lookup on
    /// the Device: `logits` is the router's `[1, experts]` row already on the Device, the chosen
    /// experts are found in the arena's slot tables by a Kernel, and the grouped launches read
    /// their places from its output. The experts the arena does not hold are listed in the
    /// result and add nothing: serving them is the next stage. A spike of S2 (task 2.5), kept
    /// beside [`Self::moe_experts_tables`], the host-resolved launch it is checked against.
    /// `None`, with nothing launched, when the forms do not allow it (more than one token, no
    /// arena, formats the grouped Kernels do not run, int8 activations off).
    pub fn moe_experts_tables_routed(
        &self,
        cache: &mut ExpertCache,
        h: &CudaDeviceBuffer,
        logits: &CudaDeviceBuffer,
        tables: [(&TensorResourceId, &ExpertTable); 3],
        routing: MoeRouting,
    ) -> Result<Option<RoutedExperts>, CudaError> {
        let started = std::time::Instant::now();
        let Some((classes, hidden, intermediate)) =
            self.routed_preamble(cache, h, logits, tables, routing)?
        else {
            return Ok(None);
        };
        let arena = cache.arena.as_mut().expect("allocated above");
        let mut output = self.zeros(&[1, hidden])?;
        let Some(layer) = self.arena_experts_routed(
            arena,
            h,
            logits,
            tables,
            classes,
            routing,
            &mut output.slice,
            [hidden, intermediate],
        )?
        else {
            return Ok(None);
        };
        let host_seconds = started.elapsed().as_secs_f64();
        let report = layer.read(self)?;
        Ok(Some(RoutedExperts {
            output,
            routed: report.routed,
            weights: report.weights,
            missing: report.missing,
            placed: report.placed,
            host_seconds,
        }))
    }

    /// The checks the routed layer shares between its immediate and its captured forms: the
    /// classes of the three tables and the layer's widths, or `None` when the forms do not allow
    /// it (more than one token, no arena, formats the grouped Kernels do not run).
    #[allow(clippy::type_complexity)]
    fn routed_preamble(
        &self,
        cache: &mut ExpertCache,
        h: &CudaDeviceBuffer,
        logits: &CudaDeviceBuffer,
        tables: [(&TensorResourceId, &ExpertTable); 3],
        routing: MoeRouting,
    ) -> Result<Option<([Class; 3], u64, u64)>, CudaError> {
        self.forbid_in_capture("moe-experts routed on the Device")?;
        cache.order_after_preload(self)?;
        Self::require_f32(&[h, logits], "moe-experts' activations and logits")?;
        let (tokens, hidden) = super::rows_cols_buf(h)?;
        let [(_, gate), (_, up), (_, down)] = tables;
        let experts = routing.experts;
        if logits.shape != [tokens, experts] {
            return Err(shape_error(format!(
                "moe-experts expects [{tokens}, {experts}] logits, got {:?}",
                logits.shape
            )));
        }
        let intermediate = gate.rows_per_expert();
        if [gate, up, down]
            .iter()
            .any(|table| table.experts() != experts)
            || [gate, up].iter().any(|table| {
                table.stored_cols() != hidden || table.rows_per_expert() != intermediate
            })
            || down.stored_cols() != intermediate
            || down.rows_per_expert() != hidden
        {
            return Err(shape_error(
                "moe-experts' expert tables do not fit its hidden width and experts",
            ));
        }
        if tokens != 1 || cache.arena(self).is_none() {
            return Ok(None);
        }
        let (Some((gate_class, _)), Some((up_class, _)), Some((down_class, _))) =
            (classify(gate), classify(up), classify(down))
        else {
            return Ok(None);
        };
        let classes = [gate_class, up_class, down_class];
        let arena = cache.arena.as_ref().expect("allocated above");
        if !classes.iter().all(|class| arena.knows(class)) {
            return Ok(None);
        }
        Ok(Some((classes, hidden, intermediate)))
    }

    /// The routed layer of [`Self::moe_experts_tables_routed`] captured into one graph that
    /// waits for the host: after its lookup the layer hands the experts the arena does not hold
    /// to `signal`, the stream waits until the host has served them ([`Self::serve_routed_misses`]
    /// and [`HostSignal::release`]) and the lookup runs again before the experts do. A layer that
    /// missed nothing releases itself and needs the host for nothing. `None`, with nothing
    /// launched, when the forms do not allow it.
    ///
    /// The graph reads `h` and `logits` and writes the layer's output at their addresses: the
    /// caller overwrites them in place between launches and keeps them alive with the graph.
    pub fn capture_routed_layer(
        &self,
        cache: &mut ExpertCache,
        h: &CudaDeviceBuffer,
        logits: &CudaDeviceBuffer,
        tables: [(&TensorResourceId, &ExpertTable); 3],
        routing: MoeRouting,
        signal: &HostSignal,
    ) -> Result<Option<CapturedRoutedLayer>, CudaError> {
        let Some((classes, hidden, intermediate)) =
            self.routed_preamble(cache, h, logits, tables, routing)?
        else {
            return Ok(None);
        };
        let arena = cache.arena.as_mut().expect("allocated above");
        let mut output = self.zeros(&[1, hidden])?;
        let Some(layer) = self.capture_routed_layer_into(
            arena,
            h,
            logits,
            tables,
            classes,
            routing,
            &mut output.slice,
            [hidden, intermediate],
            signal,
        )?
        else {
            return Ok(None);
        };
        Ok(Some(CapturedRoutedLayer { layer, output }))
    }

    /// One routed layer queued on the Kernels' stream and not waited for (`explore-component-
    /// kernel-ir-and-device-routing`, task 2.7): the Device routes, asks the host for the experts
    /// it does not hold through `signal` (as layer `layer_at`) and waits on the stream for the
    /// host to serve them ([`Self::serve_routed_misses`] and [`HostSignal::release`], by a thread
    /// that runs while this one queues the layers after it). The host never reads the logits.
    /// The layer is queued only over slot tables the Device holds current
    /// ([`RoutedQueue::StaleTables`] otherwise: [`Self::prepare_routed_tables`] with nothing in
    /// flight makes them so).
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_routed_layer(
        &self,
        cache: &mut ExpertCache,
        h: &CudaDeviceBuffer,
        logits: &CudaDeviceBuffer,
        tables: [(&TensorResourceId, &ExpertTable); 3],
        routing: MoeRouting,
        signal: &HostSignal,
        layer_at: u32,
    ) -> Result<RoutedQueue, CudaError> {
        let Some((classes, hidden, intermediate)) =
            self.routed_preamble(cache, h, logits, tables, routing)?
        else {
            return Ok(RoutedQueue::Declined);
        };
        let [(gate, _), (up, _), (down, _)] = tables;
        let ids = [gate, up, down];
        if !cache
            .arena
            .as_ref()
            .is_some_and(|arena| arena.slot_tables_current(ids))
        {
            return Ok(RoutedQueue::StaleTables);
        }
        let dims = [hidden, intermediate];
        if cache
            .routed
            .as_ref()
            .is_none_or(|work| work.top_k != routing.top_k || work.dims != dims)
        {
            // Nothing queued may still read the workspace the new one replaces: its freeing is
            // ordered after the launches before it on the stream.
            cache.routed = Some(RoutedWorkspace {
                top_k: routing.top_k,
                dims,
                layer: RoutedLayer::new(self, routing.top_k, dims)?,
            });
        }
        let mut output = self.zeros(&[1, hidden])?;
        let arena = cache.arena.as_ref().expect("allocated above");
        let work = cache.routed.as_mut().expect("allocated above");
        let queued = self.enqueue_routed_async(
            arena,
            h,
            logits,
            ids,
            classes,
            routing,
            &mut output.slice,
            dims,
            &mut work.layer,
            (signal, layer_at),
        )?;
        Ok(if queued {
            RoutedQueue::Queued(Box::new(output))
        } else {
            RoutedQueue::Declined
        })
    }

    /// Uploads the slot tables of these three matrices on the Kernels' stream, so that
    /// [`Self::enqueue_routed_layer`] finds them current. Only with nothing queued: an upload
    /// ordered after the layers in flight would overwrite what the host serves them.
    pub fn prepare_routed_tables(
        &self,
        cache: &mut ExpertCache,
        tables: [&TensorResourceId; 3],
        experts: u64,
    ) -> Result<(), CudaError> {
        if let Some(arena) = cache.arena.as_mut() {
            arena.sync_slot_tables(self, tables, experts)?;
        }
        Ok(())
    }

    /// The routed layers of `layers` captured into one graph, in order, each waiting for the host
    /// as [`Self::capture_routed_layer`] does: the host reads [`HostSignal::layer`] to know which
    /// layer's tables the request is for. The layers share their classes, routing and widths,
    /// else `None`, with nothing launched.
    pub fn capture_routed_step(
        &self,
        cache: &mut ExpertCache,
        layers: &[RoutedStepLayer<'_>],
        routing: MoeRouting,
        signal: &HostSignal,
    ) -> Result<Option<CapturedRoutedStep>, CudaError> {
        let mut shared: Option<([Class; 3], u64, u64)> = None;
        for layer in layers {
            let Some(found) =
                self.routed_preamble(cache, layer.h, layer.logits, layer.tables, routing)?
            else {
                return Ok(None);
            };
            if shared.is_some_and(|first| first != found) {
                return Ok(None);
            }
            shared = Some(found);
        }
        let Some((classes, hidden, intermediate)) = shared else {
            return Ok(None);
        };
        let arena = cache.arena.as_mut().expect("allocated above");
        let mut outputs = (0..layers.len())
            .map(|_| self.zeros(&[1, hidden]))
            .collect::<Result<Vec<_>, _>>()?;
        let steps: Vec<StepLayer<'_>> = layers
            .iter()
            .map(|layer| {
                let [(gate, _), (up, _), (down, _)] = layer.tables;
                StepLayer {
                    h: layer.h,
                    logits: layer.logits,
                    ids: [gate, up, down],
                }
            })
            .collect();
        let Some(step) = self.capture_routed_step_into(
            arena,
            &steps,
            &mut outputs,
            classes,
            routing,
            [hidden, intermediate],
            signal,
        )?
        else {
            return Ok(None);
        };
        Ok(Some(CapturedRoutedStep { step, outputs }))
    }

    /// Makes the experts `experts` of the layer's three tables resident for a captured layer
    /// that waits (the copies, the unpacking and the slot-table upload on the arena's own
    /// stream, finished when the call returns). Returns how many matrices it loaded and the
    /// seconds it took. The caller then releases the layer's wait.
    pub fn serve_routed_misses(
        &self,
        cache: &mut ExpertCache,
        tables: [(&TensorResourceId, &ExpertTable); 3],
        routing: MoeRouting,
        chosen: &[u64],
    ) -> Result<(u64, f64), CudaError> {
        let started = std::time::Instant::now();
        let [(gate_id, gate), (up_id, up), (down_id, down)] = tables;
        let (Some((gate_class, _)), Some((up_class, _)), Some((down_class, _))) =
            (classify(gate), classify(up), classify(down))
        else {
            return Err(shape_error("the routed layer's tables have no class"));
        };
        // A fresh epoch for this layer: what it holds of `chosen` is used now, and so is what
        // is loaded for it, so only what it does not read is evicted.
        cache.tick += 1;
        let (now, protect_from) = (cache.tick, cache.tick);
        let Some(arena) = cache.arena.as_mut() else {
            return Err(shape_error("the routed layer has no arena to serve"));
        };
        let mut jobs: Vec<Job<'_>> = chosen
            .iter()
            .flat_map(|&expert| {
                [
                    (gate_id, gate, gate_class),
                    (up_id, up, up_class),
                    (down_id, down, down_class),
                ]
                .into_iter()
                .map(move |(id, table, class)| Job {
                    id,
                    table,
                    class,
                    expert,
                })
            })
            .collect();
        // The matrices the arena holds first: `ensure_all` refreshes their recency as it reaches
        // them, so a miss earlier in the list could otherwise take the slot of an expert the layer
        // reads after its wait.
        jobs.sort_by_key(|job| !arena.holds(job.id, job.expert));
        let found = arena.serve_misses(
            self,
            &jobs,
            [gate_id, up_id, down_id],
            routing.experts,
            (now, protect_from),
        )?;
        cache.stats.hits += found.hits;
        cache.stats.misses += found.misses;
        cache.stats.evictions += found.evictions;
        Ok((found.misses, started.elapsed().as_secs_f64()))
    }

    /// `moe-experts` whose gate, up and down experts are read from `tables`
    /// (id and table of each) through `cache`: `logits` are the router's
    /// `[tokens, experts]` values on the host, routed as the shared
    /// semantics route them; each chosen expert runs once on the tokens that
    /// chose it, `gated_matmul` then `matmul`, and its rows are added into
    /// the output weighted. The experts are visited in expert order, so the
    /// sum is deterministic.
    pub fn moe_experts_tables(
        &self,
        cache: &mut ExpertCache,
        h: &CudaDeviceBuffer,
        logits: &HostTensor,
        tables: [(&TensorResourceId, &ExpertTable); 3],
        routing: MoeRouting,
    ) -> Result<CudaDeviceBuffer, CudaError> {
        self.forbid_in_capture("moe-experts over expert tables")?;
        cache.order_after_preload(self)?;
        let route_started = std::time::Instant::now();
        Self::require_f32(&[h], "moe-experts' activations")?;
        let (tokens, hidden) = super::rows_cols_buf(h)?;
        let [(gate_id, gate), (up_id, up), (down_id, down)] = tables;
        let experts = routing.experts;
        if logits.shape != [tokens, experts] {
            return Err(shape_error(format!(
                "moe-experts expects [{tokens}, {experts}] logits, got {:?}",
                logits.shape
            )));
        }
        let intermediate = gate.rows_per_expert();
        if [gate, up, down]
            .iter()
            .any(|table| table.experts() != experts)
            || [gate, up].iter().any(|table| {
                table.stored_cols() != hidden || table.rows_per_expert() != intermediate
            })
            || down.stored_cols() != intermediate
            || down.rows_per_expert() != hidden
        {
            return Err(shape_error(
                "moe-experts' expert tables do not fit its hidden width and experts",
            ));
        }

        // Each chosen expert with the tokens that chose it and their weights.
        let mut chosen: BTreeMap<u64, Vec<(i32, f32)>> = BTreeMap::new();
        for (token, route) in route_rows(&logits.data, tokens as usize, experts as usize, routing)
            .into_iter()
            .enumerate()
        {
            for (expert, weight) in route {
                chosen
                    .entry(expert as u64)
                    .or_default()
                    .push((token as i32, weight));
            }
        }
        cache.call_start_tick = cache.tick + 1;
        let selected: Vec<u64> = chosen.keys().copied().collect();
        cache.last_selected = selected.len() as u64;
        // Only the matrices the arena does not hold are hinted to the files: a warm decode
        // step hinted its 18 resident matrices a layer, 18 system calls (a tenth of the
        // layer's host time) for bytes already on the Device.
        for (id, table) in [(gate_id, gate), (up_id, up), (down_id, down)] {
            let wanted: Vec<u64> = match cache.arena.as_ref() {
                Some(arena) => selected
                    .iter()
                    .copied()
                    .filter(|&expert| !arena.holds(id, expert) && !arena.tier_holds(id, expert))
                    .collect(),
                None => selected.clone(),
            };
            if !wanted.is_empty() {
                table.prefetch(&wanted);
            }
        }

        cache.stats.route_seconds += route_started.elapsed().as_secs_f64();
        // One upload of every group's token ids and weights; each expert's
        // launches read their own range.
        let mut ids: Vec<i32> = Vec::new();
        let mut weights: Vec<f32> = Vec::new();
        let mut ranges: Vec<(u64, usize, usize)> = Vec::with_capacity(chosen.len());
        for (expert, routed) in &chosen {
            ranges.push((*expert, ids.len(), routed.len()));
            for (token, weight) in routed {
                ids.push(*token);
                weights.push(*weight);
            }
        }
        let out = self.zeros(&[tokens, hidden])?;
        let mut out_slice = out.slice;
        let gather = self.function("moe_gather_rows_kernel")?;
        let scatter = self.function("moe_scatter_add_kernel")?;

        let loop_started = std::time::Instant::now();
        let (read_before, upload_before) = (cache.stats.read_seconds, cache.stats.upload_seconds);
        // The arena holds all three matrices' formats, and the activations
        // can be int8-quantized: every expert runs on the arena's slots.
        // Allocated at the first call, whatever its layer holds: the cache of
        // buffers is limited once it exists.
        let arena_available = cache.arena(self).is_some();
        let arena_classes = match (classify(gate), classify(up), classify(down)) {
            (Some((gate_class, _)), Some((up_class, _)), Some((down_class, _)))
                if arena_available
                    && self.int8_activations()
                    && hidden % 32 == 0
                    && intermediate % 32 == 0
                    && !self.is_capturing() =>
            {
                cache.arena.as_ref().and_then(|arena| {
                    [gate_class, up_class, down_class]
                        .iter()
                        .all(|class| arena.knows(class))
                        .then_some([gate_class, up_class, down_class])
                })
            }
            _ => None,
        };
        // Rows an expert's group runs at once: what the int8 scratch holds.
        let chunk_rows =
            super::Q8_MATMUL_MAX_ROWS.min(super::INT8_SCRATCH_VALUES / hidden.max(intermediate));
        // One token: all its experts together, in a few launches, when they
        // are all resident at once and in the forms the Kernels group.
        let mut launched = vec![false; ranges.len()];
        if let (Some(classes), 1, false) = (arena_classes, tokens, cache.per_expert)
            && groupable(classes)
            && !ranges.is_empty()
            && ranges.len() <= GROUPED_EXPERTS
            && cache.arena.as_ref().is_some_and(|arena| {
                arena.experts_per_group(GROUPED_EXPERTS, classes) >= ranges.len()
            })
        {
            cache.tick += 1;
            let (now, protect_from) = (cache.tick, cache.tick);
            // With `hits_first` (opt-in, see `CudaKernels::hits_first_by_default`), the experts
            // whose three matrices are on the Device launch before the host reads the others': the
            // Device computes them while the files are read, where one launch after all the reads
            // left it idle for as long as they took. The sum then adds them first. The copies of
            // the misses run on their own stream and their unpacking Kernels queue behind the
            // launched experts, so nothing the launched experts read is overwritten; they are the
            // group's own, never the victim of a miss (they are touched at `now` first).
            let split = {
                let arena = cache.arena.as_ref().expect("the classes came from it");
                let (ready, missing): (Vec<usize>, Vec<usize>) =
                    (0..ranges.len()).partition(|&index| {
                        [gate_id, up_id, down_id]
                            .into_iter()
                            .all(|id| arena.holds(id, ranges[index].0))
                    });
                (cache
                    .hits_first
                    .unwrap_or_else(|| self.hits_first_by_default())
                    && !ready.is_empty()
                    && !missing.is_empty())
                .then_some([ready, missing])
            };
            let batches: Vec<Vec<usize>> = match split {
                Some(batches) => batches.into(),
                None => vec![(0..ranges.len()).collect()],
            };
            for batch in &batches {
                let jobs: Vec<Job<'_>> = batch
                    .iter()
                    .flat_map(|&index| {
                        let expert = ranges[index].0;
                        [(gate_id, gate), (up_id, up), (down_id, down)]
                            .into_iter()
                            .zip(classes)
                            .map(move |((id, table), class)| Job {
                                id,
                                table,
                                class,
                                expert,
                            })
                    })
                    .collect();
                let arena = cache.arena.as_mut().expect("the classes came from it");
                let found =
                    arena.ensure_all(self, &jobs, now, protect_from, tokens == 1, Load::Compute)?;
                cache.stats.tier_hits += found.tier_hits;
                cache.stats.tier_admitted += found.tier_admitted;
                cache.stats.hits += found.hits;
                cache.stats.misses += found.misses;
                cache.stats.evictions += found.evictions;
                cache.stats.bytes_read += found.bytes_read;
                cache.stats.read_seconds += found.read;
                cache.stats.wait_seconds += found.waited;
                cache.stats.file_seconds += found.file;
                // One token: each expert's range holds one row, its weight at `ranges[index].1`.
                let chosen: Vec<u64> = batch.iter().map(|&index| ranges[index].0).collect();
                let batch_weights: Vec<f32> = batch
                    .iter()
                    .map(|&index| weights[ranges[index].1])
                    .collect();
                let arena = cache.arena.as_ref().expect("the classes came from it");
                let ran = self.arena_experts_decode(
                    arena,
                    h,
                    [gate_id, up_id, down_id],
                    &chosen,
                    &batch_weights,
                    &mut out_slice,
                    [hidden, intermediate],
                )?;
                if !ran {
                    break;
                }
                for &index in batch {
                    launched[index] = true;
                }
                cache.stats.experts_run += chosen.len() as u64;
            }
            if launched.iter().all(|&done| done) {
                cache.stats.grouped_calls += 1;
                if batches.len() > 1 {
                    cache.stats.hits_first_calls += 1;
                }
            }
        }
        // What the grouped launches did not run goes one expert at a time (all of them when the
        // forms do not allow the grouped launch, the misses' when only the hits' did).
        let remaining: Vec<(u64, usize, usize)> = ranges
            .iter()
            .zip(&launched)
            .filter(|(_, done)| !**done)
            .map(|(range, _)| *range)
            .collect();
        // The token ids and weights each expert's launches read, uploaded once
        // for every group; the grouped launch took its weights as an argument.
        let uploads = if remaining.is_empty() {
            None
        } else {
            let sent = (
                self.stream.clone_htod(&ids)?,
                self.stream.clone_htod(&weights)?,
            );
            self.count_upload(size_of_val(&ids[..]) + size_of_val(&weights[..]));
            Some(sent)
        };
        // The arena's experts go in groups: the reads of a group's misses run
        // in parallel, then its experts compute.
        let group_len = match (arena_classes, cache.arena.as_ref()) {
            (Some(classes), Some(arena)) => arena.experts_per_group(ARENA_GROUP, classes),
            _ => 1,
        };
        for group in remaining.chunks(group_len) {
            let Some((ids_dev, weights_dev)) = uploads.as_ref() else {
                break;
            };
            if let Some(classes) = arena_classes {
                cache.tick += 1;
                let (now, protect_from) = (cache.tick, cache.tick);
                let jobs: Vec<Job<'_>> = group
                    .iter()
                    .flat_map(|&(expert, _, _)| {
                        [(gate_id, gate), (up_id, up), (down_id, down)]
                            .into_iter()
                            .zip(classes)
                            .map(move |((id, table), class)| Job {
                                id,
                                table,
                                class,
                                expert,
                            })
                    })
                    .collect();
                let arena = cache.arena.as_mut().expect("the classes came from it");
                let found =
                    arena.ensure_all(self, &jobs, now, protect_from, tokens == 1, Load::Compute)?;
                cache.stats.tier_hits += found.tier_hits;
                cache.stats.tier_admitted += found.tier_admitted;
                cache.stats.hits += found.hits;
                cache.stats.misses += found.misses;
                cache.stats.evictions += found.evictions;
                cache.stats.bytes_read += found.bytes_read;
                cache.stats.read_seconds += found.read;
                cache.stats.wait_seconds += found.waited;
                cache.stats.file_seconds += found.file;
                for &(expert, first, count) in group {
                    let arena = cache.arena.as_ref().expect("the classes came from it");
                    let mut start = 0usize;
                    while start < count {
                        let len = (count - start).min(chunk_rows as usize);
                        let n = len as u64;
                        let ids_view = ids_dev.slice(first + start..first + start + len);
                        let weights_view = weights_dev.slice(first + start..first + start + len);
                        let gathered;
                        let x = if n == tokens
                            && ids[first + start..first + start + len]
                                .iter()
                                .copied()
                                .eq(0..tokens as i32)
                        {
                            h
                        } else {
                            let mut rows = self.alloc_output((n * hidden) as usize)?;
                            let mut args = self.stream.launch_builder(&gather);
                            args.arg(&h.slice)
                                .arg(&ids_view)
                                .arg(&mut rows)
                                .arg(&n)
                                .arg(&hidden);
                            unsafe {
                                args.launch(LaunchConfig::for_num_elems((n * hidden) as u32))
                            }?;
                            gathered = CudaDeviceBuffer {
                                slice: rows,
                                shape: vec![n, hidden],
                                bf16: None,
                                f16: None,
                                q8: None,
                                tq: None,
                                kv_blocks: None,
                            };
                            &gathered
                        };
                        let projected = self
                            .arena_expert(
                                arena,
                                x,
                                [gate_id, up_id, down_id],
                                expert,
                                [n, hidden, intermediate],
                            )?
                            .ok_or_else(|| {
                                shape_error("the experts' activations cannot be quantized to int8")
                            })?;
                        let mut args = self.stream.launch_builder(&scatter);
                        args.arg(&projected.slice)
                            .arg(&ids_view)
                            .arg(&weights_view)
                            .arg(&mut out_slice)
                            .arg(&n)
                            .arg(&hidden);
                        unsafe { args.launch(LaunchConfig::for_num_elems((n * hidden) as u32)) }?;
                        start += len;
                    }
                    cache.stats.experts_run += 1;
                }
                continue;
            }
            let &(expert, first, count) = &group[0];
            // The three matrices of this expert are at least this recent:
            // what making room may not take.
            cache.tick += 1;
            let expert_tick = cache.tick;
            for (id, table) in [(gate_id, gate), (up_id, up), (down_id, down)] {
                cache.ensure(self, id, table, expert, expert_tick)?;
            }
            let (Some(gate_w), Some(up_w), Some(down_w)) = (
                cache.matrix(gate_id, expert),
                cache.matrix(up_id, expert),
                cache.matrix(down_id, expert),
            ) else {
                return Err(CudaError::new(
                    CudaErrorCode::ShapeUnsupported,
                    format!("expert {expert} left the cache while it was being run"),
                ));
            };
            let ids_view = ids_dev.slice(first..first + count);
            let weights_view = weights_dev.slice(first..first + count);
            let n = count as u64;
            // The tokens of this expert: all of them, in order, or gathered.
            let gathered;
            let x = if n == tokens
                && ids[first..first + count]
                    .iter()
                    .copied()
                    .eq(0..tokens as i32)
            {
                h
            } else {
                let mut rows = self.alloc_output((n * hidden) as usize)?;
                let mut args = self.stream.launch_builder(&gather);
                args.arg(&h.slice)
                    .arg(&ids_view)
                    .arg(&mut rows)
                    .arg(&n)
                    .arg(&hidden);
                unsafe { args.launch(LaunchConfig::for_num_elems((n * hidden) as u32)) }?;
                gathered = CudaDeviceBuffer {
                    slice: rows,
                    shape: vec![n, hidden],
                    bf16: None,
                    f16: None,
                    q8: None,
                    tq: None,
                    kv_blocks: None,
                };
                &gathered
            };
            let activated = self.gated_matmul(x, gate_w, up_w, false, false)?;
            let projected = self.matmul(&activated, down_w, false, false)?;
            let mut args = self.stream.launch_builder(&scatter);
            args.arg(&projected.slice)
                .arg(&ids_view)
                .arg(&weights_view)
                .arg(&mut out_slice)
                .arg(&n)
                .arg(&hidden);
            unsafe { args.launch(LaunchConfig::for_num_elems((n * hidden) as u32)) }?;
            cache.stats.experts_run += 1;
        }
        let missing =
            (cache.stats.read_seconds - read_before) + (cache.stats.upload_seconds - upload_before);
        cache.stats.launch_seconds += loop_started.elapsed().as_secs_f64() - missing;
        cache.stats.calls += 1;
        Ok(CudaDeviceBuffer {
            slice: out_slice,
            shape: vec![tokens, hidden],
            bf16: None,
            f16: None,
            q8: None,
            tq: None,
            kv_blocks: None,
        })
    }
}

#[cfg(test)]
mod timing {
    use super::super::{kernel_weight, pack_iq_weight, pack_iq4_weight};
    use magnetar_provider_api::packed_weight::{PackedWeight, PackedWeightFormat};

    /// The host cost of a miss at the export's dimensions: what a matrix goes
    /// through between the mapped file and the Device's memory.
    #[test]
    #[ignore = "a timing: cargo test --release --lib host_packing_timing -- --ignored --nocapture"]
    fn host_packing_timing() {
        let make = |format: PackedWeightFormat, rows: u64, cols: u64| {
            let blocks = rows * cols / format.block_elements();
            let block_bytes = format.block_bytes() as usize;
            let mut bytes: Vec<u8> = (0..blocks * format.block_bytes())
                .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
                .collect();
            // `PackedWeight::new` refuses a NaN or infinite f16 scale: every scale
            // offset of every block gets 1.0 (0x3C00), the rest stays as generated.
            for block in bytes.chunks_exact_mut(block_bytes) {
                for &offset in format.f16_scale_offsets() {
                    block[offset..offset + 2].copy_from_slice(&0x3C00_u16.to_le_bytes());
                }
            }
            PackedWeight::new(format, rows, cols, true, bytes).unwrap()
        };
        let time = |what: &str, mut f: Box<dyn FnMut()>| {
            f();
            let started = std::time::Instant::now();
            for _ in 0..20 {
                f();
            }
            eprintln!(
                "{what}: {:.3} ms",
                started.elapsed().as_secs_f64() * 1e3 / 20.0
            );
        };
        let gate = make(PackedWeightFormat::Iq2S, 640, 2560);
        time(
            "pack an IQ2_S gate (640 x 2560)",
            Box::new({
                let gate = gate.clone();
                move || {
                    std::hint::black_box(pack_iq_weight(&gate));
                }
            }),
        );
        let down = make(PackedWeightFormat::Q2_0, 2560, 640);
        time(
            "expand a Q2_0 down (2560 x 640) to Q4_0",
            Box::new({
                let down = down.clone();
                move || {
                    std::hint::black_box(kernel_weight(&down).unwrap());
                }
            }),
        );
        let expanded = kernel_weight(&down).unwrap().into_owned();
        time(
            "pack the expanded Q4_0",
            Box::new(move || {
                std::hint::black_box(pack_iq4_weight(&expanded));
            }),
        );
    }
}

#[cfg(test)]
mod route_tests {
    use super::*;

    /// A long prompt's rows routed on several threads are the rows routed one by one.
    #[test]
    fn rows_routed_on_several_threads_are_those_routed_in_order() {
        let (experts, top_k) = (64_usize, 6_u64);
        for tokens in [3_usize, 255, 256, 600, 1001] {
            let logits: Vec<f32> = (0..tokens * experts)
                .map(|index| ((index * 2_654_435_761) % 1_000) as f32 / 97.0)
                .collect();
            let routing = MoeRouting {
                experts: experts as u64,
                top_k,
                normalize: true,
            };
            let expected: Vec<Vec<(usize, f32)>> = (0..tokens)
                .map(|token| {
                    moe_route(
                        &logits[token * experts..(token + 1) * experts],
                        top_k as usize,
                        true,
                    )
                })
                .collect();
            assert_eq!(route_rows(&logits, tokens, experts, routing), expected);
        }
    }
}

#[cfg(test)]
mod ring_tests {
    use super::{WAVE, ring_slots_for};

    #[test]
    fn the_arena_takes_at_least_a_wave_of_the_rings_slots() {
        assert_eq!(ring_slots_for(0), WAVE);
        assert_eq!(ring_slots_for(1), WAVE);
        assert_eq!(ring_slots_for(64), 64);
        assert_eq!(ring_slots_for(100), 100);
    }
}

#[cfg(test)]
mod plan_tests {
    use super::ExpertCache;

    /// Planning with no table loaded leaves the arena to be planned from the tables that come
    /// later: a ranking can be offered to a Provider that holds none.
    #[test]
    fn an_arena_asked_for_before_any_table_is_planned_from_the_tables_that_follow() {
        let (.., tables, _, _) = crate::tests_conformance::moe_test_setup();
        let mut cache = ExpertCache::default();
        cache.plan_arena(std::iter::empty());
        assert!(cache.plan.is_none(), "no table plans nothing");
        cache.plan_arena(tables.iter());
        let matrices = |cache: &ExpertCache| -> u64 {
            let plan = cache.plan.as_ref().expect("the tables are planned");
            plan.iter().map(|spec| spec.matrices).sum()
        };
        let all: u64 = tables.iter().map(|table| table.experts()).sum();
        assert_eq!(matrices(&cache), all);
        // Once made, the plan stays.
        cache.plan_arena(tables.iter().take(1));
        assert_eq!(matrices(&cache), all);
    }
}
