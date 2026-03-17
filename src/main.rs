pub mod data;
pub mod hmm;
pub mod utils;

use anyhow::{Context, Result};
use clap::Parser;
use data::C4DataLoader;
use hmm::HiddenMarkovModel;
use indicatif::{ProgressBar, ProgressStyle};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Parser)]
#[command(name = "hmm-train", about = "Train an HMM on a tokenized C4 dataset")]
struct Args {
    /// Directory of preprocessed token-mode shards (produced by the preprocess binary)
    #[arg(long)]
    preprocessed_dir: PathBuf,

    /// Number of hidden states
    #[arg(long, default_value = "32")]
    num_states: i64,

    /// Number of gradient steps
    #[arg(long, default_value = "10000")]
    num_steps: usize,

    /// Sequences per gradient step
    #[arg(long, default_value = "64")]
    batch_size: usize,

    /// Maximum token length per sequence (longer sequences are truncated, shorter are zero-padded)
    #[arg(long, default_value = "256")]
    max_seq_len: usize,

    /// Adam learning rate
    #[arg(long, default_value = "3e-4")]
    learning_rate: f64,

    /// Print a JSON log line every N steps
    #[arg(long, default_value = "100")]
    log_every: usize,

    /// Number of background data-loader worker threads
    #[arg(long, default_value = "4")]
    num_workers: usize,

    /// Max number of batches to buffer in the data-loader channel
    #[arg(long, default_value = "16")]
    channel_capacity: usize,

    /// Save model weights to this path after training (.safetensors recommended)
    #[arg(long)]
    save: Option<PathBuf>,

    /// Save a checkpoint every N steps (requires --save); if unset, saves only at end
    #[arg(long)]
    save_every: Option<usize>,

    /// Optional fixed random seed for reproducibility
    #[arg(long)]
    seed: Option<i64>,

    /// Directory of preprocessed validation shards (optional; enables val NLL logging)
    #[arg(long)]
    val_dir: Option<PathBuf>,

    /// Weight for emission diversity regularisation (0 = off, try 0.01–0.1)
    #[arg(long, default_value = "0.0")]
    emission_diversity_weight: f64,

    /// Path to write NDJSON training metrics (one JSON object per line)
    #[arg(long)]
    metrics_file: Option<PathBuf>,

    /// CUDA device index to use (ignored when running on MPS or CPU)
    #[arg(long, default_value = "0")]
    gpu: usize,
}

/// Read `vocab_size` from the first `.meta` file in `dir`.
fn read_vocab_size(dir: &std::path::Path) -> Result<u32> {
    let mut metas: Vec<_> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().map(|e| e == "meta").unwrap_or(false))
        .collect();
    metas.sort();
    let first = metas.first().context("no .meta files found in preprocessed_dir")?;
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(first)?)?;
    json.get("vocab_size")
        .and_then(|v| v.as_u64())
        .map(|v| v as u32)
        .context("vocab_size field missing from meta file")
}

/// Render a slice of values as a Unicode block sparkline, e.g. `▇▆▅▄▃▂▁`.
/// Higher values → taller bars; useful for watching NLL decrease over time.
fn sparkline(values: &VecDeque<f64>) -> String {
    const BARS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    if values.is_empty() {
        return String::new();
    }
    let min = values.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = values.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let range = max - min;
    values
        .iter()
        .map(|v| {
            let idx = if range < 1e-9 {
                3 // flat line → middle bar
            } else {
                ((v - min) / range * (BARS.len() - 1) as f64).round() as usize
            };
            BARS[idx.min(BARS.len() - 1)]
        })
        .collect()
}

fn main() -> Result<()> {
    let args = Args::parse();
    let device = crate::utils::get_device(Some(args.gpu));
    if let Some(seed) = args.seed {
        tch::manual_seed(seed);
    }

    let vocab_size = read_vocab_size(&args.preprocessed_dir)?;

    let model = HiddenMarkovModel::new(args.num_states, vocab_size as i64, device);
    let mut opt = model.build_optimizer(args.learning_rate);

    let loader = C4DataLoader::new(
        &args.preprocessed_dir,
        args.batch_size,
        args.max_seq_len,
        args.num_workers,
        args.channel_capacity,
        args.seed.map(|s| s as u64),
        device,
    );

    let mut val_loader = args.val_dir.as_ref().map(|vd| {
        C4DataLoader::new(
            vd,
            args.batch_size,
            args.max_seq_len,
            args.num_workers,
            args.channel_capacity,
            args.seed.map(|s| s as u64),
            device,
        )
    });

    let pb = ProgressBar::new(args.num_steps as u64);
    pb.set_style(
        ProgressStyle::with_template(
            "[{elapsed_precise}] {bar:40.cyan/blue} {pos}/{len} steps \
             {msg} [{per_sec:.dim} • ETA {eta_precise}]",
        )
        .unwrap()
        .progress_chars("█▉▊▋▌▍▎▏  "),
    );
    pb.println(format!(
        "training  vocab_size={vocab_size}  num_states={}  batch_size={}  max_seq_len={}  lr={}{}",
        args.num_states, args.batch_size, args.max_seq_len, args.learning_rate,
        args.seed.map(|s| format!("  seed={s}")).unwrap_or_default(),
    ));

    let interrupted = Arc::new(AtomicBool::new(false));
    ctrlc::set_handler({
        let interrupted = Arc::clone(&interrupted);
        move || interrupted.store(true, Ordering::Relaxed)
    })
    .expect("failed to set Ctrl+C handler");

    // Rolling window of nll_per_seq values for the sparkline (last 40 log points)
    const SPARK_LEN: usize = 40;
    let mut history: VecDeque<f64> = VecDeque::with_capacity(SPARK_LEN + 1);

    for (step, (batch, lengths)) in loader.take(args.num_steps).enumerate() {
        if interrupted.load(Ordering::Relaxed) {
            pb.println("interrupted — saving and exiting");
            break;
        }
        // batch: Int64 tensor of shape [batch_size, max_seq_len]; lengths: actual token counts
        let total_tokens: usize = lengths.iter().sum();

        opt.zero_grad();
        let nll = model.batch_nll_2d(&batch, &lengths);
        let nll_per_tok = &nll / total_tokens as f64;
        if args.emission_diversity_weight > 0.0 {
            (&nll_per_tok - args.emission_diversity_weight * model.emission_diversity_loss()).backward();
        } else {
            nll_per_tok.backward();
        }
        opt.clip_grad_norm(1.0);
        opt.step();

        pb.inc(1);

        if let (Some(n), Some(path)) = (args.save_every, &args.save) {
            if (step + 1) % n == 0 {
                if let Err(e) = model.save(path) {
                    pb.println(format!("warning: checkpoint save failed: {e}"));
                } else {
                    pb.println(format!("checkpoint saved to {} (step {})", path.display(), step + 1));
                }
            }
        }

        if step % args.log_every == 0 {
            let nll_per_token: f64 = nll_per_tok.double_value(&[]);

            // Update rolling history and sparkline
            history.push_back(nll_per_token);
            if history.len() > SPARK_LEN {
                history.pop_front();
            }
            let spark = sparkline(&history);

            pb.set_message(format!("nll/tok={nll_per_token:.4}  {spark}"));

            let mut val_nll_per_token_opt: Option<f64> = None;
            if let Some(ref mut vl) = val_loader {
                let maybe_batch = match vl.next() {
                    some @ Some(_) => some,
                    None => {
                        // Loader exhausted — recreate and try once more
                        *vl = C4DataLoader::new(
                            args.val_dir.as_ref().unwrap(),
                            args.batch_size,
                            args.max_seq_len,
                            args.num_workers,
                            args.channel_capacity,
                            args.seed.map(|s| s as u64),
                            device,
                        );
                        vl.next()
                    }
                };
                if let Some((val_batch, val_lengths)) = maybe_batch {
                    let val_total: usize = val_lengths.iter().sum();
                    let val_nll: f64 = tch::no_grad(|| {
                        model.batch_nll_2d(&val_batch, &val_lengths).double_value(&[])
                    });
                    let val_nll_per_token = val_nll / val_total as f64;
                    val_nll_per_token_opt = Some(val_nll_per_token);
                    pb.println(format!("  val nll/tok={val_nll_per_token:.4}"));
                }
            }

            if let Some(ref path) = args.metrics_file {
                let mut obj = serde_json::json!({
                    "step": step,
                    "train_nll_per_tok": nll_per_token,
                });
                if let Some(v) = val_nll_per_token_opt {
                    obj["val_nll_per_tok"] = serde_json::json!(v);
                }
                let line = serde_json::to_string(&obj).unwrap() + "\n";
                let _ = std::fs::OpenOptions::new()
                    .create(true).append(true)
                    .open(path)
                    .and_then(|mut f| std::io::Write::write_all(&mut f, line.as_bytes()));
            }
        }
    }

    if interrupted.load(Ordering::Relaxed) {
        pb.finish_with_message("interrupted");
    } else {
        pb.finish_with_message("training complete");
    }

    if let Some(path) = &args.save {
        model.save(path)?;
        eprintln!("model saved to {}", path.display());
    }

    Ok(())
}
