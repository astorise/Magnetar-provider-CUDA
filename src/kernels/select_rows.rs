//! The columns that sampling steps can still choose from, found where the
//! logits are (`keep-sampling-on-device`), for all rows of a pass at once
//! (`select-tokens-in-one-ask`): one upload, two launches at most and one
//! download, however many rows are asked for. A row can name the columns it
//! allows (`mask-rows-on-the-device`).

use cudarc::driver::{LaunchConfig, PushKernelArg};
use magnetar_provider_api::{
    RowSelection, RowSelectionRequest, SamplingCandidateRequest, SamplingCandidates,
};

use super::{CudaDeviceBuffer, CudaKernels};
use crate::error::{CudaError, CudaErrorCode};

/// The words of a `RowRequest` of `kernels.cu`.
const REQUEST_WORDS: usize = 12;

/// Pairs that come down with the first download; only a longer list costs a
/// second one.
const HEAD_PAIRS: usize = 512;

/// Where the candidates of one row are, in the words of the answer.
struct CandidateWords {
    always: Vec<u32>,
    limit: usize,
    head: usize,
    rest: usize,
}

impl CandidateWords {
    /// How many pairs the head holds.
    fn head_pairs(&self) -> usize {
        self.limit.min(HEAD_PAIRS)
    }

    /// The count, the cut, the scores of `always`, then the first pairs.
    fn head_len(&self) -> usize {
        2 + self.always.len() + 2 * self.head_pairs()
    }
}

fn unsupported(message: String) -> CudaError {
    CudaError::new(CudaErrorCode::ShapeUnsupported, message)
}

impl CudaKernels {
    /// For each `(row, request)` of `rows`, over row `row` of `logits`
    /// (`ProviderExecutionApi::select_rows`), either the column of a greedy
    /// selection or the candidates of a sampling step. `None` when no column
    /// but the `always` ones is eligible, or when more candidates than
    /// `limit` are within the margin.
    ///
    /// An `always` column whose score is not finite is not returned; every
    /// other `always` column is returned whatever its score. A margin that is
    /// negative or NaN answers `None` even when an eligible column exists: no
    /// column reaches a cut above the maximum, or a NaN cut.
    ///
    /// This call cannot be captured in a graph: it allocates and copies in
    /// both directions, and it does not call `forbid_in_capture`.
    pub fn select_rows(
        &self,
        logits: &CudaDeviceBuffer,
        rows: &[(u64, RowSelectionRequest<'_>)],
    ) -> Result<Vec<Option<RowSelection>>, CudaError> {
        Self::require_f32(&[logits], "the logits of a selection")?;
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let cols = *(logits.shape.last()).ok_or_else(|| unsupported("no columns".into()))?;
        let held = logits.slice.len() as u64 / cols.max(1);
        let columns = (u32::try_from(cols).ok())
            .filter(|columns| *columns > 0)
            .ok_or_else(|| unsupported(format!("{cols} columns")))?;

        // The requests, then the lists they name. The answer starts with a
        // key of two words for each row.
        let mut asked = vec![0_u32; REQUEST_WORDS * rows.len()];
        let mut at = 2 * rows.len();
        let mut candidates = Vec::with_capacity(rows.len());
        for (index, &(row, request)) in rows.iter().enumerate() {
            if row >= held {
                return Err(unsupported(format!(
                    "no logits row {row} of {held} rows of {cols} columns"
                )));
            }
            let (excluded, value, allowed) = match request {
                RowSelectionRequest::Greedy {
                    excluded,
                    temperature,
                    allowed,
                } => (excluded, temperature, allowed),
                RowSelectionRequest::Candidates { request, allowed } => {
                    (&request.excluded[..], request.margin, allowed)
                }
            };
            if let Some(allowed) =
                allowed.filter(|allowed| allowed.len() as u64 != cols.div_ceil(64))
            {
                return Err(unsupported(format!(
                    "{} words of allowed columns for {cols} columns",
                    allowed.len()
                )));
            }
            let ranges_at = asked.len();
            for range in excluded {
                asked.extend([range.start, range.end].map(|column| column.min(cols) as u32));
            }
            let always_at = asked.len();
            let words = match request {
                RowSelectionRequest::Greedy { .. } => None,
                RowSelectionRequest::Candidates { request, .. } => {
                    let words = CandidateWords {
                        always: always_columns(request, allowed, columns)?,
                        limit: request.limit.min(columns) as usize,
                        head: at,
                        rest: 0,
                    };
                    at += words.head_len();
                    asked.extend(&words.always);
                    Some(words)
                }
            };
            asked[REQUEST_WORDS * index..][..5].copy_from_slice(&[
                row as u32,
                u32::from(words.is_some()),
                value.to_bits(),
                excluded.len() as u32,
                ranges_at as u32,
            ]);
            asked[REQUEST_WORDS * index + 5] = (asked.len() - always_at) as u32;
            asked[REQUEST_WORDS * index + 6] = always_at as u32;
            if let Some(allowed) = allowed {
                asked[REQUEST_WORDS * index + 11] = asked.len() as u32;
                asked.extend((allowed.iter()).flat_map(|word| [*word as u32, (word >> 32) as u32]));
            }
            candidates.push(words);
        }
        let heads_end = at;
        for (index, words) in candidates.iter_mut().enumerate() {
            let Some(words) = words else { continue };
            words.rest = at;
            at += 2 * (words.limit - words.head_pairs());
            let places = [words.limit, words.head_pairs(), words.head, words.rest];
            asked[REQUEST_WORDS * index + 7..][..4]
                .copy_from_slice(&places.map(|place| place as u32));
        }

        let asked_dev = self.stream.clone_htod(&asked)?;
        self.count_upload(size_of_val(&asked[..]));
        let found_dev = self.stream.alloc_zeros::<u32>(at)?;
        let config = LaunchConfig {
            grid_dim: (columns.div_ceil(256).min(256), rows.len() as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let any = candidates.iter().any(Option::is_some);
        for kernel in ["select_maximum_kernel", "select_candidates_kernel"]
            .into_iter()
            .take(1 + usize::from(any))
        {
            let func = self.function(kernel)?;
            let mut args = self.stream.launch_builder(&func);
            args.arg(&logits.slice)
                .arg(&columns)
                .arg(&asked_dev)
                .arg(&found_dev);
            unsafe { args.launch(config) }?;
        }
        let found = self.stream.clone_dtoh(&found_dev.slice(0..heads_end))?;
        self.count_download(size_of_val(&found[..]));

        (candidates.iter().zip(found.as_chunks::<2>().0))
            .map(|(words, key)| {
                let Some(words) = words else {
                    let [column, score] = *key;
                    // The complement of the column, under the score's bits.
                    return Ok((score != 0).then(|| RowSelection::Column(u64::from(!column))));
                };
                let head = &found[words.head..][..words.head_len()];
                let count = head[0] as usize;
                // The maximum itself is within the margin: none means no
                // eligible column.
                if count == 0 || count > words.limit {
                    return Ok(None);
                }
                let (scores, pairs) = head[2..].split_at(words.always.len());
                let mut pairs = pairs[..2 * count.min(words.head_pairs())].to_vec();
                if count > words.head_pairs() {
                    let rest = words.rest..words.rest + 2 * (count - words.head_pairs());
                    self.count_download(rest.len() * size_of::<u32>());
                    pairs.extend(self.stream.clone_dtoh(&found_dev.slice(rest))?);
                }
                let mut scores: Vec<(u32, f32)> = (words.always.iter().zip(scores))
                    .map(|(column, bits)| (*column, f32::from_bits(*bits)))
                    .filter(|(_, score)| score.is_finite())
                    .chain(
                        (pairs.as_chunks::<2>().0.iter())
                            .map(|[column, bits]| (*column, f32::from_bits(*bits))),
                    )
                    .collect();
                scores.sort_unstable_by_key(|(column, _)| *column);
                Ok(Some(RowSelection::Candidates(SamplingCandidates {
                    cut: f32::from_bits(head[1]),
                    scores,
                })))
            })
            .collect()
    }

    /// [`Self::select_rows`] for the greedy column of one row.
    pub fn greedy_select(
        &self,
        logits: &CudaDeviceBuffer,
        row: u64,
        excluded: &[std::ops::Range<u64>],
        temperature: f32,
    ) -> Result<Option<u64>, CudaError> {
        let request = RowSelectionRequest::Greedy {
            excluded,
            temperature,
            allowed: None,
        };
        let found = self.select_rows(logits, &[(row, request)])?.pop().flatten();
        Ok(found.and_then(|found| match found {
            RowSelection::Column(column) => Some(column),
            RowSelection::Candidates(_) => None,
        }))
    }

    /// [`Self::select_rows`] for the candidates of one row.
    pub fn sampling_candidates(
        &self,
        logits: &CudaDeviceBuffer,
        row: u64,
        request: &SamplingCandidateRequest,
    ) -> Result<Option<SamplingCandidates>, CudaError> {
        let request = RowSelectionRequest::Candidates {
            request,
            allowed: None,
        };
        let found = self.select_rows(logits, &[(row, request)])?.pop().flatten();
        Ok(found.and_then(|found| match found {
            RowSelection::Candidates(candidates) => Some(candidates),
            RowSelection::Column(_) => None,
        }))
    }
}

/// The `always` columns of `request` that it does not exclude and `allowed`
/// allows.
fn always_columns(
    request: &SamplingCandidateRequest,
    allowed: Option<&[u64]>,
    columns: u32,
) -> Result<Vec<u32>, CudaError> {
    let mut always = Vec::with_capacity(request.always.len());
    let mut last = None;
    for &column in &request.always {
        if column >= columns || last.is_some_and(|last| last >= column) {
            return Err(unsupported(format!(
                "column {column} is not in ascending order within {columns} columns"
            )));
        }
        last = Some(column);
        let excluded = (request.excluded.iter()).any(|range| range.contains(&u64::from(column)));
        let allows = |words: &[u64]| words[column as usize / 64] >> (column % 64) & 1 == 1;
        if !excluded && allowed.is_none_or(allows) {
            always.push(column);
        }
    }
    Ok(always)
}
