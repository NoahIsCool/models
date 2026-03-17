use crossbeam_channel::{bounded, Receiver};
use memmap2::Mmap;
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::Rng;
use rand::SeedableRng;
use serde::Deserialize;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use tch::{Device, Kind, Tensor};

// ─── Internal shard representation ───────────────────────────────────────────

#[derive(Deserialize, Clone)]
struct ShardMeta {
    #[serde(default)]
    num_seqs: u64,
    #[serde(default)]
    vocab_size: u32,
}

#[derive(Clone)]
struct ShardInfo {
    bin_path: PathBuf,
    idx_path: PathBuf,
    meta: ShardMeta,
}

// ─── Shard discovery ──────────────────────────────────────────────────────────

fn scan_shards(dir: &Path) -> Result<Vec<ShardInfo>, anyhow::Error> {
    let mut meta_files: Vec<PathBuf> = match std::fs::read_dir(dir) {
        Ok(entries) => entries
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("meta"))
            .collect(),
        Err(e) => {
            return Err(anyhow::anyhow!("Cannot read preprocessed dir {}: {e}", dir.display()));
        }
    };
    meta_files.sort();

    let mut shards = Vec::new();
    for meta_path in meta_files {
        let meta_str = match std::fs::read_to_string(&meta_path) {
            Ok(s) => s,
            Err(_) => continue,
        };
        let json: serde_json::Value = match serde_json::from_str(&meta_str) {
            Ok(v) => v,
            Err(_) => continue,
        };
        if json.get("mode").and_then(|m| m.as_str()) != Some("tokens") {
            eprintln!("warning: skipping non-token shard {}", meta_path.display());
            continue;
        }
        let meta: ShardMeta = match serde_json::from_value(json) {
            Ok(m) => m,
            Err(_) => continue,
        };
        let stem = meta_path
            .file_stem()
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        let bin_path = meta_path.with_file_name(format!("{stem}.bin"));
        let idx_path = meta_path.with_file_name(format!("{stem}.idx"));
        if bin_path.exists() && idx_path.exists() {
            shards.push(ShardInfo { bin_path, idx_path, meta });
        }
    }
    Ok(shards)
}

// ─── Batch reader ─────────────────────────────────────────────────────────────

fn read_token_batch(
    shard: &ShardInfo,
    batch_size: usize,
    max_seq_len: usize,
    rng: &mut impl Rng,
    device: Device,
) -> Option<(Tensor, Vec<usize>)> {
    let bin_file = File::open(&shard.bin_path).ok()?;
    let idx_file = File::open(&shard.idx_path).ok()?;
    let bin: Mmap = unsafe { Mmap::map(&bin_file).ok()? };
    let idx: Mmap = unsafe { Mmap::map(&idx_file).ok()? };

    if idx.len() % 8 != 0 {
        return None; // truncated index file — skip shard
    }
    let num_seqs = idx.len() / 8;
    if num_seqs == 0 {
        return None;
    }

    let mut order: Vec<usize> = (0..num_seqs).collect();
    order.shuffle(rng);

    // Pre-allocate zeroed buffer (padding token = 0)
    let mut data = vec![0i64; batch_size * max_seq_len];
    let mut count = 0usize;
    let mut lengths = vec![0usize; batch_size];

    for &seq_i in order.iter().take(batch_size) {
        let off_bytes = &idx[seq_i * 8..(seq_i + 1) * 8];
        let off = u64::from_le_bytes(off_bytes.try_into().unwrap()) as usize;
        if off + 4 > bin.len() {
            return None;
        }
        let token_count =
            u32::from_le_bytes(bin[off..off + 4].try_into().unwrap()) as usize;
        let copy_len = token_count.min(max_seq_len);
        if off + 4 + copy_len * 8 > bin.len() {
            return None;
        }
        let row = &mut data[count * max_seq_len..(count + 1) * max_seq_len];
        for (i, chunk) in bin[off + 4..off + 4 + copy_len * 8]
            .chunks_exact(8)
            .enumerate()
        {
            row[i] = i64::from_le_bytes(chunk.try_into().unwrap());
        }
        lengths[count] = copy_len;
        count += 1;
    }

    if count == 0 {
        return None;
    }

    let tensor = Tensor::from_slice(&data[..count * max_seq_len])
        .reshape([count as i64, max_seq_len as i64])
        .to_kind(Kind::Int64)
        .to(device);
    Some((tensor, lengths[..count].to_vec()))
}

// ─── DataLoader ───────────────────────────────────────────────────────────────

pub struct C4DataLoader {
    rx: Receiver<(Tensor, Vec<usize>)>,
    _workers: Vec<thread::JoinHandle<()>>,
}

impl C4DataLoader {
    /// Create a streaming DataLoader backed by `num_workers` background threads.
    ///
    /// * `preprocessed_dir` – directory produced by the `preprocess` binary.
    /// * `batch_size`        – sequences per batch.
    /// * `max_seq_len`       – sequences are truncated / zero-padded to this length.
    /// * `num_workers`       – background producer threads.
    /// * `channel_capacity`  – max buffered batches (bounds peak memory usage).
    /// * `seed`              – optional RNG seed for reproducibility; each worker gets `seed ^ worker_index`.
    /// * `device`            – target device for tensors.
    pub fn new(
        preprocessed_dir: impl AsRef<Path>,
        batch_size: usize,
        max_seq_len: usize,
        num_workers: usize,
        channel_capacity: usize,
        seed: Option<u64>,
        device: Device,
    ) -> Self {
        let shards = Arc::new(scan_shards(preprocessed_dir.as_ref()).unwrap_or_default());

        let (tx, rx) = bounded::<(Tensor, Vec<usize>)>(channel_capacity);

        let workers: Vec<_> = (0..num_workers.max(1))
            .map(|i| {
                let shards = Arc::clone(&shards);
                let tx = tx.clone();
                thread::spawn(move || {
                    if shards.is_empty() {
                        return;
                    }
                    let mut rng = match seed {
                        Some(s) => SmallRng::seed_from_u64(s ^ i as u64),
                        None => SmallRng::from_entropy(),
                    };
                    let mut consecutive_failures: u32 = 0;
                    loop {
                        let shard_i = rng.gen_range(0..shards.len());
                        let shard = &shards[shard_i];
                        match read_token_batch(shard, batch_size, max_seq_len, &mut rng, device) {
                            Some((t, lengths)) => {
                                consecutive_failures = 0;
                                if tx.send((t, lengths)).is_err() {
                                    break; // receiver was dropped — shut down
                                }
                            }
                            None => {
                                consecutive_failures += 1;
                                if consecutive_failures == 50 {
                                    eprintln!(
                                        "warning: data worker {i} has had {consecutive_failures} consecutive failures reading batches"
                                    );
                                }
                                thread::sleep(Duration::from_millis(
                                    (consecutive_failures as u64 * 5).min(10),
                                ));
                            }
                        }
                    }
                })
            })
            .collect();

        // Drop the local sender so the channel closes when all workers exit.
        drop(tx);

        Self { rx, _workers: workers }
    }
}

impl Iterator for C4DataLoader {
    type Item = (Tensor, Vec<usize>);

    fn next(&mut self) -> Option<Self::Item> {
        self.rx.recv().ok()
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;

    fn write_token_shard(dir: &Path, shard_num: u32, seqs: &[&[i64]]) {
        let bin_path = dir.join(format!("shard_{shard_num:05}.bin"));
        let idx_path = dir.join(format!("shard_{shard_num:05}.idx"));
        let meta_path = dir.join(format!("shard_{shard_num:05}.meta"));

        let mut bin = File::create(&bin_path).unwrap();
        let mut idx = File::create(&idx_path).unwrap();

        let mut offset: u64 = 0;
        for seq in seqs {
            idx.write_all(&offset.to_le_bytes()).unwrap();
            bin.write_all(&(seq.len() as u32).to_le_bytes()).unwrap();
            for &tok in *seq {
                bin.write_all(&tok.to_le_bytes()).unwrap();
            }
            offset += 4 + seq.len() as u64 * 8;
        }

        let meta = serde_json::json!({
            "mode": "tokens",
            "vocab_size": 1000u32,
            "num_seqs": seqs.len() as u64,
        });
        std::fs::write(meta_path, meta.to_string()).unwrap();
    }

    fn tmp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir()
            .join(format!("c4_test_{}_{}", std::process::id(), tag));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_token_batch_shape() {
        let dir = tmp_dir("tokens");
        let seq_a = vec![1i64, 2, 3, 4, 5];
        let seq_b = vec![10i64, 20, 30];
        let seq_c = vec![100i64, 200, 300, 400];
        write_token_shard(&dir, 0, &[&seq_a, &seq_b, &seq_c]);

        const MAX_SEQ: usize = 8;
        let mut loader = C4DataLoader::new(&dir, 2, MAX_SEQ, 1, 4, None, Device::Cpu);

        let (t, lengths) = loader.next().expect("expected a batch");
        let shape = t.size();
        assert_eq!(shape.len(), 2);
        assert_eq!(shape[0], 2, "batch_size=2");
        assert_eq!(shape[1], MAX_SEQ as i64, "max_seq_len={MAX_SEQ}");
        assert_eq!(lengths.len(), 2, "expected 2 lengths");
        for &l in &lengths {
            assert!(l <= MAX_SEQ, "length {l} exceeds MAX_SEQ={MAX_SEQ}");
        }

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_read_token_batch_truncated_shard_returns_none() {
        let dir = tmp_dir("truncated");
        // Write a shard where the bin file is truncated (only has the length header, not the actual tokens)
        let bin_path = dir.join("shard_00001.bin");
        let idx_path = dir.join("shard_00001.idx");
        let meta_path = dir.join("shard_00001.meta");

        // Write idx: offset 0
        let mut idx_file = File::create(&idx_path).unwrap();
        idx_file.write_all(&0u64.to_le_bytes()).unwrap();
        drop(idx_file);

        // Write bin: says there are 10 tokens but only writes the header (4 bytes), no token data
        let mut bin_file = File::create(&bin_path).unwrap();
        bin_file.write_all(&10u32.to_le_bytes()).unwrap(); // claims 10 tokens
        // Deliberately truncated: don't write the 80 bytes of token data
        drop(bin_file);

        // Write meta
        let meta = serde_json::json!({
            "mode": "tokens",
            "vocab_size": 1000u32,
            "num_seqs": 1u64,
        });
        std::fs::write(&meta_path, meta.to_string()).unwrap();

        let shard = ShardInfo {
            bin_path: bin_path.clone(),
            idx_path: idx_path.clone(),
            meta: ShardMeta { num_seqs: 1, vocab_size: 1000 },
        };
        let mut rng = rand::thread_rng();
        let result = read_token_batch(&shard, 1, 10, &mut rng, Device::Cpu);
        assert!(result.is_none(), "expected None for truncated shard");

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_scan_shards_missing_dir_returns_error() {
        let missing = std::path::Path::new("/tmp/this_dir_does_not_exist_hmm_test_abc123");
        let result = scan_shards(missing);
        assert!(result.is_err(), "scan_shards should return Err for missing dir");
    }
}
