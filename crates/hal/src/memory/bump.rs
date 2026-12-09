use crate::error::{HalError, Result};

/// Bump sub-allocation shared by every arena backend.
pub(super) struct BumpCursor {
    backend: &'static str,
    capacity: usize,
    used: usize,
}

impl BumpCursor {
    pub(super) fn new(backend: &'static str, capacity: usize) -> Self {
        Self {
            backend,
            capacity,
            used: 0,
        }
    }

    /// Returns the aligned byte offset of a fresh `bytes`-long span.
    pub(super) fn take(&mut self, bytes: usize, align: usize) -> Result<usize> {
        let offset = self.used.next_multiple_of(align.max(1));
        let end = offset
            .checked_add(bytes)
            .filter(|&end| end <= self.capacity);
        let Some(end) = end else {
            return Err(HalError::OutOfSpace {
                backend: self.backend,
                requested: bytes,
                available: self.capacity.saturating_sub(offset),
                capacity: self.capacity,
            });
        };
        self.used = end;
        Ok(offset)
    }

    pub(super) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(super) fn used(&self) -> usize {
        self.used
    }
}
