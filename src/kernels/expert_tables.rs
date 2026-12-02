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
use magnetar_provider_api::packed_weight::PackedWeightFormat;
use magnetar_provider_api::{ExpertTable, HostTensor};

use super::{CudaDeviceBuffer, CudaKernels};
use crate::error::{CudaError, CudaErrorCode};

/// The Device memory a cache leaves free, at least, for the activations, the
/// KV history and the allocator: a tenth of the Device's memory or this.
const MIN_RESERVE_BYTES: u64 = 2 << 30;

/// The least a release gives back: 512 MiB.
const MIN_RELEASE_BYTES: u64 = 512 << 20;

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
    pub upload_seconds: f64,
    pub launch_seconds: f64,
}

/// What decides whether one matrix's memory can hold another: the format the
/// Kernels read, and the stored geometry.
type Class = (PackedWeightFormat, u64, u64);

struct Entry {
    buffer: CudaDeviceBuffer,
    bytes: u64,
    last_use: u64,
    /// `None` for a matrix kept dequantized (a format with no Kernel).
    class: Option<Class>,
}

/// The expert matrices on the Device, keyed by (table, expert).
#[derive(Default)]
pub struct ExpertCache {
    entries: HashMap<(TensorResourceId, u64), Entry>,
    /// The bytes the entries take on the Device.
    held: u64,
    tick: u64,
    budget: Option<u64>,
    stats: ExpertCacheStats,
}

impl ExpertCache {
    /// A cache that may take `bytes` of the Device, whatever is free.
    pub fn with_budget(bytes: u64) -> Self {
        Self {
            budget: Some(bytes),
            ..Self::default()
        }
    }

    pub fn stats(&self) -> ExpertCacheStats {
        ExpertCacheStats {
            resident: self.entries.len() as u64,
            resident_bytes: self.held,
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

impl CudaKernels {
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
        for token in 0..tokens as usize {
            let row = &logits.data[token * experts as usize..(token + 1) * experts as usize];
            for (expert, weight) in moe_route(row, routing.top_k as usize, routing.normalize) {
                chosen
                    .entry(expert as u64)
                    .or_default()
                    .push((token as i32, weight));
            }
        }
        let selected: Vec<u64> = chosen.keys().copied().collect();
        for table in [gate, up, down] {
            table.prefetch(&selected);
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
        for (expert, first, count) in ranges {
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
