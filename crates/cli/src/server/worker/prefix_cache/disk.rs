use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use fs2::FileExt;
use ion_engine::{HybridCacheManager, KV_PAGE_TOKENS, PagedHybridCache, PrefixSnapshotStorage};
use serde::Serialize;

use crate::{RuntimeArgs, session::Session};

const MAGIC: &[u8] = b"IONPFX\0\x01";
const MAX_FILE_BYTES: usize = 768 << 20;
const MIN_PREFIX_TOKENS: usize = 4096;

#[derive(Serialize)]
struct PackFile {
    path: PathBuf,
    bytes: u64,
    modified_ns: u128,
}

pub(in crate::server::worker) struct DiskPrefixCache {
    dir: PathBuf,
    identity: Vec<u8>,
    max_context: usize,
    saved_tokens: Vec<u32>,
    pending_restore: bool,
}

impl DiskPrefixCache {
    pub(in crate::server::worker) fn new(
        args: &RuntimeArgs,
        session: &Session,
        max_context: usize,
    ) -> anyhow::Result<Option<Self>> {
        let Some(dir) = args.prefix_cache_dir.clone() else {
            return Ok(None);
        };
        if max_context <= MIN_PREFIX_TOKENS {
            return Ok(None);
        }
        let target = session.model.dir.root();
        let mut files = pack_files(target)?;
        files.push(session.model.dir.tokenizer_path());
        if let Some(draft) = session.dflash_checkpoint() {
            files.extend(pack_files(draft)?);
        }
        let files = files
            .into_iter()
            .map(|path| {
                let metadata = path.metadata()?;
                Ok(PackFile {
                    path: path.canonicalize()?,
                    bytes: metadata.len(),
                    modified_ns: metadata.modified()?.duration_since(UNIX_EPOCH)?.as_nanos(),
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let plan = &session.plan;
        let identity = serde_json::to_vec(&(
            max_context,
            session.device.sm.to_string(),
            plan.weight_description(),
            format!("{:?}", plan.kv_precision),
            plan.compressed_indexer,
            plan.speculation_depth,
            args.router_threshold.to_bits(),
            files,
        ))?;
        Ok(Some(Self {
            dir,
            identity,
            max_context,
            saved_tokens: Vec::new(),
            pending_restore: true,
        }))
    }

    pub(in crate::server::worker) fn restore(
        &mut self,
        cache: &mut PagedHybridCache,
        storage: &mut dyn PrefixSnapshotStorage,
        prompt: &[u32],
    ) -> anyhow::Result<()> {
        if !self.pending_restore || prompt.len() <= MIN_PREFIX_TOKENS {
            return Ok(());
        }
        let (tokens, mut reader) = match self.open_snapshot(storage) {
            Ok(Some(snapshot)) => snapshot,
            Ok(None) => {
                self.pending_restore = false;
                return Ok(());
            }
            Err(error) => {
                self.pending_restore = false;
                return Err(error);
            }
        };
        let matches = prompt.len() > tokens.len() && prompt.starts_with(&tokens);
        self.saved_tokens = tokens;
        if matches {
            self.pending_restore = false;
            if cache
                .lookup_prefix(prompt)
                .is_none_or(|hit| hit.tokens < self.saved_tokens.len())
            {
                let result = cache.import_prefix(&self.saved_tokens, |hit| {
                    storage.read_prefix_snapshot(hit, &self.saved_tokens, &mut reader)
                });
                if result.is_err() {
                    self.saved_tokens.clear();
                }
                result?;
                eprintln!(
                    "prefix cache       restored {} tokens",
                    self.saved_tokens.len()
                );
            }
        }
        Ok(())
    }

    pub(in crate::server::worker) fn save(
        &mut self,
        cache: &PagedHybridCache,
        storage: &dyn PrefixSnapshotStorage,
        prompt: &[u32],
    ) -> anyhow::Result<()> {
        if prompt.len() <= MIN_PREFIX_TOKENS {
            return Ok(());
        }
        let fixed_bytes = self.header_bytes() + storage.prefix_snapshot_bytes(0);
        let page_bytes = storage.prefix_snapshot_bytes(1) - storage.prefix_snapshot_bytes(0)
            + KV_PAGE_TOKENS * size_of::<u32>();
        let budget_tokens =
            MAX_FILE_BYTES.saturating_sub(fixed_bytes) / page_bytes * KV_PAGE_TOKENS;
        let Some(hit) = cache.lookup_page_aligned_prefix(prompt, budget_tokens) else {
            return Ok(());
        };
        if hit.tokens < MIN_PREFIX_TOKENS
            || (prompt.starts_with(&self.saved_tokens)
                && hit.tokens < self.saved_tokens.len() + MIN_PREFIX_TOKENS)
        {
            return Ok(());
        }
        let tokens = &prompt[..hit.tokens];
        fs::create_dir_all(&self.dir)?;
        let lock = private_file()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(self.dir.join("prefix.lock"))?;
        if let Err(err) = lock.try_lock_exclusive() {
            if err.raw_os_error() == fs2::lock_contended_error().raw_os_error() {
                return Ok(());
            }
            return Err(err.into());
        }
        let pending = self.dir.join("prefix.pending");
        let _ = fs::remove_file(&pending);
        let file = private_file().create_new(true).write(true).open(&pending)?;
        let result = (|| -> anyhow::Result<()> {
            let mut writer = BufWriter::new(file);
            writer.write_all(MAGIC)?;
            writer.write_all(&self.identity)?;
            writer.write_all(&(hit.tokens as u32).to_le_bytes())?;
            for token in tokens {
                writer.write_all(&token.to_le_bytes())?;
            }
            storage.write_prefix_snapshot(&hit, &mut writer)?;
            writer.flush()?;
            writer.get_ref().sync_all()?;
            drop(writer);
            fs::rename(&pending, self.dir.join("prefix.bin"))?;
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_file(&pending);
        }
        result?;
        self.saved_tokens.clear();
        self.saved_tokens.extend_from_slice(tokens);
        self.pending_restore = false;
        eprintln!("prefix cache       saved {} tokens", tokens.len());
        Ok(())
    }

    fn header_bytes(&self) -> usize {
        MAGIC.len() + self.identity.len() + size_of::<u32>()
    }

    fn open_snapshot(
        &self,
        storage: &dyn PrefixSnapshotStorage,
    ) -> anyhow::Result<Option<(Vec<u32>, BufReader<File>)>> {
        let file = match File::open(self.dir.join("prefix.bin")) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let bytes = file.metadata()?.len();
        anyhow::ensure!(
            bytes <= MAX_FILE_BYTES as u64,
            "prefix cache exceeds disk budget"
        );
        let mut reader = BufReader::new(file);
        let mut header = vec![0; self.header_bytes()];
        reader.read_exact(&mut header)?;
        let (magic, rest) = header.split_at(MAGIC.len());
        let (identity, count) = rest.split_at(self.identity.len());
        anyhow::ensure!(
            magic == MAGIC && identity == self.identity,
            "incompatible prefix cache identity or format"
        );
        let count = u32::from_le_bytes(count.try_into()?) as usize;
        anyhow::ensure!(
            (MIN_PREFIX_TOKENS..self.max_context).contains(&count) && count % KV_PAGE_TOKENS == 0,
            "invalid prefix cache length"
        );
        let expected = self.header_bytes()
            + count * size_of::<u32>()
            + storage.prefix_snapshot_bytes(count / KV_PAGE_TOKENS);
        anyhow::ensure!(
            bytes == expected as u64,
            "prefix cache file length mismatch"
        );
        let mut tokens = Vec::with_capacity(count);
        for _ in 0..count {
            let mut token = [0; 4];
            reader.read_exact(&mut token)?;
            tokens.push(u32::from_le_bytes(token));
        }
        Ok(Some((tokens, reader)))
    }
}

fn pack_files(root: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut files = vec![root.join("config.json")];
    for entry in fs::read_dir(root)? {
        let path = entry?.path();
        if path.extension().is_some_and(|ext| ext == "safetensors") {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

fn private_file() -> OpenOptions {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let mut options = OpenOptions::new();
        options.mode(0o600);
        options
    }
    #[cfg(not(unix))]
    {
        OpenOptions::new()
    }
}
