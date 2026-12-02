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

use std::collections::{BTreeMap, HashMap, HashSet};

use cudarc::driver::{LaunchConfig, PushKernelArg};
use magnetar_core::TensorResourceId;
use magnetar_provider_api::operator_semantics::{MoeRouting, moe_route};
use magnetar_provider_api::{ExpertTable, HostTensor};

use super::expert_arena::{Class, ClassSpec, ExpertArena, Job, classify, groupable};
use super::{CudaDeviceBuffer, CudaKernels};
use crate::error::{CudaError, CudaErrorCode};

/// The Device memory a cache leaves free, at least, for the activations, the
/// KV history and the allocator: a tenth of the Device's memory or this.
const MIN_RESERVE_BYTES: u64 = 2 << 30;

/// The least a release gives back: 512 MiB.
const MIN_RELEASE_BYTES: u64 = 512 << 20;
/// Experts whose misses the arena reads together (three matrices each, so
/// a group is at most one wave of its ring).
const ARENA_GROUP: usize = 5;
/// The most experts one token's grouped launch takes.
const GROUPED_EXPERTS: usize = 16;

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
}

/// The experts of each layer, most used first: the ranking a seeded cache starts from. Read
/// from a file of Strata's expert-profile format (`STRP`: a 24-byte header of the magic, then
/// five little-endian u32 (version, layers, experts, slots, ranked pairs), then the
/// ranked (layer, expert) pairs as two little-endian u16 each).
#[derive(Clone, Debug, Default)]
pub struct ExpertProfile {
    per_layer: Vec<Vec<u16>>,
}

impl ExpertProfile {
    /// A profile of the given experts, most used first, for each layer.
    pub fn from_layers(per_layer: Vec<Vec<u16>>) -> Self {
        Self { per_layer }
    }

    /// Reads the `STRP` format.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let word = |at: usize| -> Result<u32, String> {
            bytes
                .get(at..at + 4)
                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .ok_or_else(|| "an expert profile ends inside its header".to_string())
        };
        if bytes.get(..4) != Some(b"STRP") {
            return Err("not an expert profile (no STRP magic)".into());
        }
        let (layers, ranked) = (word(8)? as usize, word(20)? as usize);
        let pairs = bytes
            .get(24..24 + 4 * ranked)
            .ok_or_else(|| format!("an expert profile of {ranked} pairs is cut short"))?;
        let mut per_layer = vec![Vec::new(); layers];
        for pair in pairs.as_chunks::<4>().0 {
            let (layer, expert) = (
                u16::from_le_bytes([pair[0], pair[1]]) as usize,
                u16::from_le_bytes([pair[2], pair[3]]),
            );
            if let Some(list) = per_layer.get_mut(layer) {
                list.push(expert);
            }
        }
        Ok(Self { per_layer })
    }

    /// The experts of `layer`, most used first (none past the profile's layers).
    pub fn ranked(&self, layer: u64) -> &[u16] {
        self.per_layer
            .get(layer as usize)
            .map_or(&[], Vec::as_slice)
    }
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
    arena_failed: bool,
    /// One token's experts one launch each (`arena_experts_decode`) is the
    /// default; set for a comparison with the expert-by-expert path.
    per_expert: bool,
    tick: u64,
    budget: Option<u64>,
    stats: ExpertCacheStats,
    /// The share of the arena's slots the profile may pin (`MAGNETAR_CUDA_PINNED_FRACTION`
    /// when not set here; none by default: every miss is admitted and the least recently
    /// used matrix goes, the arena's behaviour before the profile), the profile
    /// (`MAGNETAR_CUDA_EXPERT_PROFILE` when not set here) and the layers already seeded.
    pinned_fraction: Option<f64>,
    profile: Option<ExpertProfile>,
    profile_tried: bool,
    seeded: HashSet<u64>,
}

impl ExpertCache {
    /// This cache, with `fraction` of its arena's slots pinned to the experts `profile`
    /// ranks first in each layer (read at the layer's first call, never evicted).
    pub fn with_pinning(mut self, fraction: f64, profile: ExpertProfile) -> Self {
        self.pinned_fraction = Some(fraction);
        self.profile = Some(profile);
        self.profile_tried = true;
        self
    }

    /// A cache whose arena (for the formats it holds) is `bytes` large.
    pub fn with_arena_budget(bytes: u64) -> Self {
        Self {
            arena_budget: Some(bytes),
            ..Self::default()
        }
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

    pub fn stats(&self) -> ExpertCacheStats {
        ExpertCacheStats {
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

    /// The share of slots to pin: what was set, else `MAGNETAR_CUDA_PINNED_FRACTION`, and
    /// nothing without a profile (`MAGNETAR_CUDA_EXPERT_PROFILE` names its file).
    fn pinning_fraction(&mut self) -> f64 {
        let fraction = self.pinned_fraction.unwrap_or_else(|| {
            std::env::var("MAGNETAR_CUDA_PINNED_FRACTION")
                .ok()
                .and_then(|value| value.trim().parse::<f64>().ok())
                .unwrap_or(0.0)
        });
        if fraction <= 0.0 {
            return 0.0;
        }
        if self.profile.is_none() && !self.profile_tried {
            self.profile_tried = true;
            self.profile = std::env::var("MAGNETAR_CUDA_EXPERT_PROFILE")
                .ok()
                .and_then(|path| {
                    std::fs::read(&path)
                        .map_err(|error| error.to_string())
                        .and_then(|bytes| ExpertProfile::from_bytes(&bytes))
                        .map_err(|error| eprintln!("expert profile {path}: {error}"))
                        .ok()
                });
        }
        if self.profile.is_none() {
            return 0.0;
        }
        eprintln!(
            "expert arena: {:.0} % of the slots pinned to the profile's first experts",
            fraction.clamp(0.0, 0.9) * 100.0
        );
        fraction
    }

    /// Plans the arena from every table the Provider holds (once): which
    /// geometries there are and how many matrices of each.
    pub fn plan_arena<'a>(&mut self, tables: impl Iterator<Item = &'a ExpertTable>) {
        if self.plan.is_some() {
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
    /// memory less a reserve of 3 GiB (or a fifth of the Device), or
    /// `MAGNETAR_CUDA_EXPERT_CACHE_BYTES`. The cache that holds the matrices
    /// of the formats the arena does not is then limited to 1 GiB.
    fn arena(&mut self, kernels: &CudaKernels) -> Option<&mut ExpertArena> {
        if self.arena.is_none() && !self.arena_failed {
            let fraction = if self.plan.as_ref().is_some_and(|plan| !plan.is_empty()) {
                self.pinning_fraction()
            } else {
                0.0
            };
            let plan = self.plan.as_ref().filter(|plan| !plan.is_empty());
            match plan {
                None => self.arena_failed = true,
                Some(plan) => {
                    let budget = match self.arena_budget.or_else(|| {
                        std::env::var("MAGNETAR_CUDA_EXPERT_CACHE_BYTES")
                            .ok()
                            .and_then(|value| value.trim().parse::<u64>().ok())
                    }) {
                        Some(bytes) => bytes,
                        None => match kernels.stream().context().mem_get_info() {
                            Ok((free, total)) => {
                                let reserve = (total as u64 / 5).max(3 << 30);
                                (free as u64).saturating_sub(reserve)
                            }
                            Err(_) => 0,
                        },
                    };
                    match ExpertArena::new(kernels, plan, budget, fraction) {
                        Ok(arena) => {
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

    /// The bytes the cache may take: `MAGNETAR_CUDA_EXPERT_CACHE_BYTES`, or
    /// what is free on the Device now less a reserve of a tenth of it (at
    /// least [`MIN_RESERVE_BYTES`]), decided once, at the first miss, when
    /// the model's own weights are on the Device.
    fn budget(&mut self, kernels: &CudaKernels) -> u64 {
        if let Some(budget) = self.budget {
            return budget;
        }
        let budget = match std::env::var("MAGNETAR_CUDA_EXPERT_CACHE_BYTES")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
        {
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
        let bytes = match (&buffer.q8, &buffer.bf16) {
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

impl CudaKernels {
    /// Pins the profile's first experts of this table's layer into the arena (once a layer):
    /// as many as the pinned slots of the three matrices' classes share out evenly over the
    /// model's tables, read in the normal waves and never evicted. Nothing without a profile,
    /// a pinned fraction or a layer number in the table's name.
    fn seed_pinned(
        &self,
        cache: &mut ExpertCache,
        [(gate_id, gate), (up_id, up), (down_id, down)]: [(&TensorResourceId, &ExpertTable); 3],
        classes: [Class; 3],
    ) -> Result<(), CudaError> {
        let Some(layer) = crate::executor::layer_of(gate_id.as_str()) else {
            return Ok(());
        };
        let Some(profile) = cache.profile.as_ref() else {
            return Ok(());
        };
        let Some(arena) = cache.arena.as_ref() else {
            return Ok(());
        };
        let quota = arena.pin_quota(classes, gate.experts()) as usize;
        if quota == 0 || cache.seeded.contains(&layer) {
            return Ok(());
        }
        let wanted: Vec<u64> = profile
            .ranked(layer)
            .iter()
            .map(|&expert| u64::from(expert))
            .filter(|&expert| expert < gate.experts())
            .take(quota)
            .collect();
        cache.seeded.insert(layer);
        let jobs: Vec<Job<'_>> = wanted
            .iter()
            .flat_map(|&expert| {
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
        cache.tick += 1;
        let now = cache.tick;
        let arena = cache.arena.as_mut().expect("the arena was found above");
        arena.ensure_pinned(self, &jobs, now)?;
        Ok(())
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
        let selected: Vec<u64> = chosen.keys().copied().collect();
        // Only the matrices the arena does not hold are hinted to the files: a warm decode
        // step hinted its 18 resident matrices a layer, 18 system calls (a tenth of the
        // layer's host time) for bytes already on the Device.
        for (id, table) in [(gate_id, gate), (up_id, up), (down_id, down)] {
            let wanted: Vec<u64> = match cache.arena.as_ref() {
                Some(arena) => selected
                    .iter()
                    .copied()
                    .filter(|&expert| !arena.holds(id, expert))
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
        let ids_dev = self.stream.clone_htod(&ids)?;
        let weights_dev = self.stream.clone_htod(&weights)?;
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
        // The profile's first experts of this layer take the arena's pinned slots, once.
        if let Some(classes) = arena_classes {
            self.seed_pinned(
                cache,
                [(gate_id, gate), (up_id, up), (down_id, down)],
                classes,
            )?;
        }
        // Rows an expert's group runs at once: what the int8 scratch holds.
        let chunk_rows =
            super::Q8_MATMUL_MAX_ROWS.min(super::INT8_SCRATCH_VALUES / hidden.max(intermediate));
        // One token: all its experts together, in a few launches, when they
        // are all resident at once and in the forms the Kernels group.
        let mut grouped = false;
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
            let jobs: Vec<Job<'_>> = ranges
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
            let found = arena.ensure_all(self, &jobs, now, protect_from)?;
            cache.stats.hits += found.hits;
            cache.stats.misses += found.misses;
            cache.stats.evictions += found.evictions;
            cache.stats.bytes_read += found.bytes_read;
            cache.stats.read_seconds += found.read;
            cache.stats.wait_seconds += found.waited;
            cache.stats.file_seconds += found.file;
            let chosen: Vec<u64> = ranges.iter().map(|&(expert, _, _)| expert).collect();
            let arena = cache.arena.as_ref().expect("the classes came from it");
            grouped = self.arena_experts_decode(
                arena,
                h,
                [gate_id, up_id, down_id],
                &chosen,
                &weights_dev,
                &mut out_slice,
                [hidden, intermediate],
            )?;
            if grouped {
                cache.stats.experts_run += chosen.len() as u64;
                cache.stats.grouped_calls += 1;
            }
        }
        // The arena's experts go in groups: the reads of a group's misses run
        // in parallel, then its experts compute.
        let group_len = match (arena_classes, cache.arena.as_ref()) {
            (Some(classes), Some(arena)) => arena.experts_per_group(ARENA_GROUP, classes),
            _ => 1,
        };
        for group in ranges.chunks(group_len) {
            if grouped {
                break;
            }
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
                let found = arena.ensure_all(self, &jobs, now, protect_from)?;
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
                                q8: None,
                                tq: None,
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
                    q8: None,
                    tq: None,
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
            q8: None,
            tq: None,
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
            let bytes: Vec<u8> = (0..blocks * format.block_bytes())
                .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
                .collect();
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
mod profile_tests {
    use super::*;

    /// The `STRP` file: a magic, five u32 and the ranked (layer, expert) pairs as u16.
    fn strp(layers: u32, pairs: &[(u16, u16)]) -> Vec<u8> {
        let mut bytes = b"STRP".to_vec();
        for word in [1_u32, layers, 512, pairs.len() as u32, pairs.len() as u32] {
            bytes.extend(word.to_le_bytes());
        }
        for (layer, expert) in pairs {
            bytes.extend(layer.to_le_bytes());
            bytes.extend(expert.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn a_profile_ranks_each_layers_experts_in_file_order() {
        let bytes = strp(3, &[(1, 7), (0, 5), (1, 2), (2, 9), (0, 1), (9, 4)]);
        let profile = ExpertProfile::from_bytes(&bytes).unwrap();
        assert_eq!(profile.ranked(0), [5, 1]);
        assert_eq!(profile.ranked(1), [7, 2]);
        assert_eq!(profile.ranked(2), [9]);
        // A pair past the profile's layers is dropped, a layer past them ranks nothing.
        assert!(profile.ranked(3).is_empty() && profile.ranked(99).is_empty());
    }

    #[test]
    fn a_file_that_is_not_a_profile_is_refused() {
        assert!(ExpertProfile::from_bytes(b"GGUF").is_err());
        assert!(ExpertProfile::from_bytes(b"STRP\x01").is_err());
        let mut cut = strp(1, &[(0, 1), (0, 2)]);
        cut.truncate(cut.len() - 2);
        assert!(ExpertProfile::from_bytes(&cut).is_err());
    }
}
