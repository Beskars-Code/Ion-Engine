use std::io::{Read, Write};

use ion_hal::{Region, Residency};

use super::super::state::RecurrentSnapshot;
use super::Qwen4Runtime;
use crate::cache::{KV_PAGE_TOKENS, PrefixHit, PrefixSnapshotStorage};
use crate::error::{EngineError, Result};

const TRANSFER_BYTES: usize = 4 << 20;

impl Qwen4Runtime {
    pub(crate) fn prefix_snapshot_storage(&mut self) -> Option<&mut dyn PrefixSnapshotStorage> {
        if self.mtp_kv_pool.is_none() {
            Some(self)
        } else {
            None
        }
    }

    fn disk_snapshot(&self, hit: &PrefixHit) -> Result<&RecurrentSnapshot> {
        if hit.tokens < 4096
            || hit.tokens >= self.max_context
            || hit.tokens % KV_PAGE_TOKENS != 0
            || hit.tokens / KV_PAGE_TOKENS != hit.kv_blocks.len()
            || self.mtp_kv_pool.is_some()
        {
            return Err(EngineError::InvalidPrefixSnapshot);
        }
        self.snapshots
            .get(hit.snapshot.0 as usize)
            .ok_or(EngineError::InvalidPrefixSnapshot)
    }

    fn transfer_snapshot(
        &self,
        snapshot: &RecurrentSnapshot,
        hit: &PrefixHit,
        mut transfer: impl FnMut(&Region, &mut [u8]) -> Result<()>,
    ) -> Result<()> {
        self.stream.synchronize()?;
        let mut buffer = vec![0; TRANSFER_BYTES];
        let mut visit = |region: &Region, offset: usize, len: usize| {
            for start in (0..len).step_by(TRANSFER_BYTES) {
                let size = (len - start).min(TRANSFER_BYTES);
                transfer(
                    &region.subregion(offset + start, size)?,
                    &mut buffer[..size],
                )?;
            }
            Ok(())
        };
        for region in snapshot.regions() {
            visit(region, 0, region.bytes())?;
        }
        self.kv_pool.visit_snapshot_pages(&hit.kv_blocks, visit)
    }
}

impl PrefixSnapshotStorage for Qwen4Runtime {
    fn prefix_snapshot_bytes(&self, pages: usize) -> usize {
        let per_snapshot = self
            .snapshots
            .first()
            .map_or(0, |snapshot| snapshot.regions().map(Region::bytes).sum());
        per_snapshot + self.kv_pool.snapshot_page_bytes() * pages
    }

    fn write_prefix_snapshot(&self, hit: &PrefixHit, output: &mut dyn Write) -> Result<()> {
        let snapshot = self.disk_snapshot(hit)?;
        if snapshot.token_history.len() != hit.tokens {
            return Err(EngineError::InvalidPrefixSnapshot);
        }
        self.transfer_snapshot(snapshot, hit, |region, buffer| {
            if region.residency() == Residency::PinnedHostMapped {
                unsafe { region.read_host_mapped(buffer)? };
            } else {
                region.read_to_host(buffer)?;
            }
            output.write_all(buffer)?;
            Ok(())
        })
    }

    fn read_prefix_snapshot(
        &mut self,
        hit: &PrefixHit,
        tokens: &[u32],
        input: &mut dyn Read,
    ) -> Result<()> {
        if tokens.len() != hit.tokens || tokens.iter().any(|&token| token >= self.config.vocab_size)
        {
            return Err(EngineError::InvalidPrefixSnapshot);
        }
        self.scratch.invalidate_qsa_cold_cache();
        let snapshot = self.disk_snapshot(hit)?;
        self.transfer_snapshot(snapshot, hit, |region, buffer| {
            input.read_exact(buffer)?;
            region.write_from_host(buffer)?;
            Ok(())
        })?;
        let snapshot = &mut self.snapshots[hit.snapshot.0 as usize];
        snapshot.token_history.clear();
        snapshot.token_history.extend_from_slice(tokens);
        Ok(())
    }
}
