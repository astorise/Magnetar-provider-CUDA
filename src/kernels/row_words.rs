//! What a replay moves of a captured pass over one row of each of several
//! sessions (`replay-passes-over-any-stores`): each by-row launch reads, in a
//! table on the Device, what to add to its row's position and to the
//! addresses of its stores.

use cudarc::driver::{CudaSlice, DevicePtr};

use super::{CapturedStep, CudaKernels};
use crate::error::{CudaError, CudaErrorCode};

/// Words that the table of one capture holds: those of 16 rows in 146 layers.
const TABLE_WORDS: usize = 1 << 14;

/// One word of the table, zero while the pass runs as captured.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum RowWord {
    /// Added to the position captured for this row.
    Position(usize),
    /// Added to the address of the store that was captured there.
    Store(u64),
}

/// The table of one capture, and what each of its words is.
pub(super) struct RowWords {
    device: CudaSlice<u64>,
    words: Vec<RowWord>,
}

impl CudaKernels {
    /// Allocates the table of the next capture of by-row launches, unless one
    /// is ready: nothing may allocate while capturing.
    pub(super) fn prepare_row_words(&self) -> Result<(), CudaError> {
        let mut ready = self.row_words.lock().unwrap();
        if ready.is_none() {
            *ready = Some(self.stream.alloc_zeros::<u64>(TABLE_WORDS)?);
        }
        Ok(())
    }

    /// While capturing, the device address of the words of a by-row launch,
    /// given in the order it reads them, after recording that the launch stays
    /// within bounds for replay offsets up to `max_offset`, which advance
    /// `attributes`. Zero (nothing to add) outside a capture.
    pub(super) fn moved_words(
        &self,
        attributes: &[&str],
        max_offset: u64,
        words: &[RowWord],
    ) -> Result<u64, CudaError> {
        let mut capture = self.capture.lock().unwrap();
        let Some(capture) = capture.as_mut() else {
            return Ok(0);
        };
        // The executor checks a replay's positions against its offset, so a
        // capture that does not advance them replays at offset 0 only.
        let advances = |name: &&str| capture.advancing.contains(*name);
        capture.max_offset = match attributes.iter().all(advances) {
            true => capture.max_offset.min(max_offset),
            false => 0,
        };
        if capture.rows.is_none() {
            capture.rows = (self.row_words.lock().unwrap().take()).map(|device| RowWords {
                device,
                words: Vec::new(),
            });
        }
        let room = |table: &&mut RowWords| table.words.len() + words.len() <= table.device.len();
        let Some(table) = capture.rows.as_mut().filter(room) else {
            let reason = "a pass with more by-row launches than a replay moves";
            capture.failure.get_or_insert_with(|| reason.into());
            return Err(CudaError::new(CudaErrorCode::CaptureUnsupported, reason));
        };
        let start = table.words.len();
        table.words.extend_from_slice(words);
        let (address, _sync) = table.device.device_ptr(&self.stream);
        Ok(address + (start * size_of::<u64>()) as u64)
    }

    /// Launches a captured step, every attribute as captured and each word of
    /// its by-row launches set to what `moved` gives. Launches nothing when
    /// `moved` lacks one.
    pub(crate) fn launch_captured_moved(
        &self,
        step: &mut CapturedStep,
        moved: impl Fn(RowWord) -> Option<u64>,
    ) -> Result<(), CudaError> {
        self.launch_with_words(step, 0, moved)
    }

    pub(super) fn launch_with_words(
        &self,
        step: &mut CapturedStep,
        offset: u64,
        moved: impl Fn(RowWord) -> Option<u64>,
    ) -> Result<(), CudaError> {
        if let Some(table) = &mut step.rows {
            let words: Option<Vec<u64>> = table.words.iter().map(|&word| moved(word)).collect();
            let words = words.ok_or_else(|| {
                CudaError::new(
                    CudaErrorCode::ExecutionFailed,
                    "a replay does not say where a captured row goes",
                )
            })?;
            self.stream.memcpy_htod(&words, &mut table.device)?;
        }
        self.stream.memcpy_htod(&[offset], &mut step.offset)?;
        step.graph.0.launch()?;
        Ok(())
    }
}
