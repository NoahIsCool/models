use anyhow::{Context, Result};
use clap::Parser;
use flate2::read::GzDecoder;
use indicatif::{ProgressBar, ProgressStyle};
use rayon::prelude::*;
use serde::Deserialize;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokenizers::Tokenizer;

#[derive(Parser)]
#[command(name = "preprocess", about = "Preprocess C4 dataset shards into token-ID binary format")]
struct Args {
    /// Input directory containing C4 .json.gz shards
    #[arg(long)]
    input_dir: PathBuf,

    /// Output directory for preprocessed binary shards
    #[arg(long)]
    output_dir: PathBuf,

    /// HuggingFace tokenizer: file path or model ID (e.g. "gpt2")
    #[arg(long, default_value = "gpt2")]
    tokenizer: String,

    /// Number of parallel worker threads (CPU/tokenization parallelism)
    #[arg(long, default_value = "8")]
    jobs: usize,

    /// Max concurrent NAS file opens. Decoupled from --jobs so you can run
    /// many CPU threads while capping the number of simultaneous network
    /// connections to the storage server (prevents EHOSTDOWN / os error 112).
    #[arg(long, default_value = "32")]
    io_concurrency: usize,

    /// Retry attempts on transient network errors (exponential backoff: 1, 2, 4 … 60 s)
    #[arg(long, default_value = "5")]
    retries: usize,

    /// Process only the first N shards (for testing)
    #[arg(long)]
    shards: Option<usize>,

    /// Output directory for validation shards (optional)
    #[arg(long)]
    val_dir: Option<PathBuf>,

    /// Fraction of shards to hold out for validation, e.g. 0.05 = 5% (requires --val-dir)
    #[arg(long, default_value = "0.05")]
    val_split: f64,
}

#[derive(Deserialize)]
struct C4Record {
    text: String,
}

/// Extract the zero-padded shard index from a filename like
/// `c4-train.00000-of-01024.json.gz`.
fn extract_shard_num(filename: &str) -> Option<u32> {
    for part in filename.split('.') {
        if let Some(dash) = part.find("-of-") {
            if let Ok(n) = part[..dash].parse::<u32>() {
                return Some(n);
            }
        }
    }
    None
}

/// Load a tokenizer from a file path (if the path exists) or a HuggingFace model ID.
fn load_tokenizer(spec: &str) -> Result<Tokenizer> {
    if Path::new(spec).exists() {
        Tokenizer::from_file(spec)
            .map_err(|e| anyhow::anyhow!("loading tokenizer from file: {e}"))
    } else {
        Tokenizer::from_pretrained(spec, None)
            .map_err(|e| anyhow::anyhow!("loading tokenizer '{spec}' from HuggingFace: {e}"))
    }
}

/// Returns true for transient NAS / network errors that are worth retrying.
/// Covers EHOSTDOWN (112), ETIMEDOUT (110), ECONNRESET (104),
/// ENETUNREACH (101), ENETDOWN (100), and standard ErrorKind variants.
fn is_transient_io(e: &std::io::Error) -> bool {
    matches!(
        e.kind(),
        std::io::ErrorKind::ConnectionRefused
            | std::io::ErrorKind::ConnectionReset
            | std::io::ErrorKind::ConnectionAborted
            | std::io::ErrorKind::TimedOut
            | std::io::ErrorKind::BrokenPipe
            | std::io::ErrorKind::NotConnected
    ) || matches!(
        e.raw_os_error(),
        Some(100) | Some(101) | Some(104) | Some(110) | Some(112)
    )
}

fn is_transient_anyhow(e: &anyhow::Error) -> bool {
    e.chain()
        .any(|cause| cause.downcast_ref::<std::io::Error>().map(is_transient_io).unwrap_or(false))
}

// ─── Counting semaphore (limits concurrent NAS connections) ───────────────────

struct Semaphore {
    tx: crossbeam_channel::Sender<()>,
    rx: crossbeam_channel::Receiver<()>,
}

impl Semaphore {
    fn new(n: usize) -> Self {
        let (tx, rx) = crossbeam_channel::bounded(n);
        for _ in 0..n {
            tx.send(()).unwrap();
        }
        Self { tx, rx }
    }

    fn acquire(&self) -> SemaphoreGuard<'_> {
        self.rx.recv().unwrap();
        SemaphoreGuard(self)
    }
}

struct SemaphoreGuard<'a>(&'a Semaphore);

impl Drop for SemaphoreGuard<'_> {
    fn drop(&mut self) {
        let _ = self.0.tx.send(());
    }
}

// ─── Shard processing ─────────────────────────────────────────────────────────

/// Write one shard in token-ID mode.
///
/// Binary layout:
///   shard_XXXXX.bin  – sequence of `[u32 token_count][i64 token_ids…]` records
///   shard_XXXXX.idx  – array of `u64` byte offsets (one per sequence)
///   shard_XXXXX.meta – `{"mode":"tokens","vocab_size":V,"num_seqs":N}`
///
/// `.meta` is written last; its presence marks the shard as fully written.
fn process_token_shard(
    input_path: &Path,
    output_dir: &Path,
    tokenizer: &Tokenizer,
    pb: &ProgressBar,
) -> Result<()> {
    let filename = input_path
        .file_name()
        .and_then(|n| n.to_str())
        .context("invalid filename")?;
    let shard_num = extract_shard_num(filename)
        .with_context(|| format!("could not extract shard number from {filename}"))?;

    let bin_path = output_dir.join(format!("shard_{shard_num:05}.bin"));
    let idx_path = output_dir.join(format!("shard_{shard_num:05}.idx"));
    let meta_path = output_dir.join(format!("shard_{shard_num:05}.meta"));

    // `.meta` is written last, so its presence means this shard is complete.
    if meta_path.exists() {
        pb.println(format!("shard {shard_num:05}: already done, skipping"));
        return Ok(());
    }

    let file = File::open(input_path)
        .with_context(|| format!("opening {}", input_path.display()))?;
    let gz = GzDecoder::new(file);
    let reader = BufReader::new(gz);

    let mut bin = BufWriter::new(File::create(&bin_path)?);
    let mut idx = BufWriter::new(File::create(&idx_path)?);

    let vocab_size = tokenizer.get_vocab_size(true) as u32;
    let mut offset: u64 = 0;
    let mut num_seqs: u64 = 0;

    for line in reader.lines() {
        let line = line.with_context(|| format!("reading {}", input_path.display()))?;
        if line.trim().is_empty() {
            continue;
        }
        let record: C4Record = serde_json::from_str(&line)?;
        let encoding = tokenizer
            .encode(record.text.as_str(), false)
            .map_err(|e| anyhow::anyhow!("tokenization error: {e}"))?;
        let ids = encoding.get_ids();
        let token_count = ids.len() as u32;

        idx.write_all(&offset.to_le_bytes())?;
        bin.write_all(&token_count.to_le_bytes())?;
        for &id in ids {
            bin.write_all(&(id as i64).to_le_bytes())?;
        }

        offset += 4 + ids.len() as u64 * 8;
        num_seqs += 1;
    }

    bin.flush()?;
    idx.flush()?;

    // Write .meta last — marks the shard as complete.
    let meta = serde_json::json!({
        "mode": "tokens",
        "vocab_size": vocab_size,
        "num_seqs": num_seqs,
    });
    fs::write(&meta_path, meta.to_string())?;

    pb.println(format!("shard {shard_num:05}: {num_seqs} seqs  (vocab_size={vocab_size})"));
    Ok(())
}

/// Wraps `process_token_shard` with:
///   - skip-completed check (before acquiring semaphore)
///   - semaphore-gated I/O (limits concurrent NAS connections)
///   - exponential-backoff retry on transient network errors
fn process_with_retry(
    input_path: &Path,
    output_dir: &Path,
    tokenizer: &Tokenizer,
    pb: &ProgressBar,
    sem: &Semaphore,
    retries: usize,
) -> Result<()> {
    // Fast skip check — no semaphore slot needed for a stat call.
    if let Some(filename) = input_path.file_name().and_then(|n| n.to_str()) {
        if let Some(shard_num) = extract_shard_num(filename) {
            if output_dir.join(format!("shard_{shard_num:05}.meta")).exists() {
                pb.println(format!("shard {shard_num:05}: already done, skipping"));
                return Ok(());
            }
        }
    }

    for attempt in 0..=retries {
        // Release the semaphore slot before sleeping so other threads can proceed.
        let result = {
            let _guard = sem.acquire();
            process_token_shard(input_path, output_dir, tokenizer, pb)
        };

        match result {
            Ok(()) => return Ok(()),
            Err(ref e) if is_transient_anyhow(e) && attempt < retries => {
                let delay_secs = (1u64 << attempt).min(60);
                pb.println(format!(
                    "transient NAS error on {} (attempt {}/{}), retrying in {delay_secs}s: {e:#}",
                    input_path.display(),
                    attempt + 1,
                    retries,
                ));
                std::thread::sleep(Duration::from_secs(delay_secs));
            }
            Err(e) => return Err(e),
        }
    }
    unreachable!()
}

// ─── main ─────────────────────────────────────────────────────────────────────

fn main() -> Result<()> {
    let args = Args::parse();

    fs::create_dir_all(&args.output_dir)?;

    let mut input_files: Vec<PathBuf> = fs::read_dir(&args.input_dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.ends_with(".json.gz"))
                .unwrap_or(false)
        })
        .collect();
    input_files.sort();

    if let Some(n) = args.shards {
        input_files.truncate(n);
    }

    // Split into train / val
    let val_files: Vec<PathBuf> = if let Some(ref vd) = args.val_dir {
        fs::create_dir_all(vd)?;
        let val_count = ((input_files.len() as f64 * args.val_split).ceil() as usize)
            .min(input_files.len());
        input_files.split_off(input_files.len() - val_count)
    } else {
        Vec::new()
    };
    let train_files = input_files;

    let tokenizer = Arc::new(load_tokenizer(&args.tokenizer)?);
    let sem = Arc::new(Semaphore::new(args.io_concurrency));

    let total = train_files.len() + val_files.len();
    let pb = ProgressBar::new(total as u64);
    pb.set_style(
        ProgressStyle::with_template(
            "[{elapsed_precise}] {bar:40.cyan/blue} {pos}/{len} shards \
             [{per_sec:.dim} • ETA {eta_precise}]",
        )
        .unwrap()
        .progress_chars("█▉▊▋▌▍▎▏  "),
    );
    pb.println(format!(
        "preprocessing {} train + {} val shards  jobs={}  io_concurrency={}  retries={}  tokenizer={}",
        train_files.len(),
        val_files.len(),
        args.jobs,
        args.io_concurrency,
        args.retries,
        args.tokenizer,
    ));

    let pool = rayon::ThreadPoolBuilder::new().num_threads(args.jobs).build()?;
    let output_dir = args.output_dir.clone();
    let retries = args.retries;

    pool.install(|| {
        train_files.par_iter().for_each(|path| {
            if let Err(e) =
                process_with_retry(path, &output_dir, &tokenizer, &pb, &sem, retries)
            {
                pb.println(format!("error: {}: {e:#}", path.display()));
            }
            pb.inc(1);
        });

        if let Some(ref vd) = args.val_dir {
            val_files.par_iter().for_each(|path| {
                if let Err(e) =
                    process_with_retry(path, vd, &tokenizer, &pb, &sem, retries)
                {
                    pb.println(format!("error (val): {}: {e:#}", path.display()));
                }
                pb.inc(1);
            });
        }
    });

    pb.finish_with_message("done");
    Ok(())
}
