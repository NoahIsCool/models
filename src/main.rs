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
    let device = crate::utils::get_device();

    let vocab_size = read_vocab_size(&args.preprocessed_dir)?;

    let model = HiddenMarkovModel::new(args.num_states, vocab_size as i64, device);
    let mut opt = model.build_optimizer(args.learning_rate);

    let loader = C4DataLoader::new(
        &args.preprocessed_dir,
        args.batch_size,
        args.max_seq_len,
        args.num_workers,
        args.channel_capacity,
        device,
    );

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
        "training  vocab_size={vocab_size}  num_states={}  batch_size={}  max_seq_len={}  lr={}",
        args.num_states, args.batch_size, args.max_seq_len, args.learning_rate,
    ));

    // Rolling window of nll_per_seq values for the sparkline (last 40 log points)
    const SPARK_LEN: usize = 40;
    let mut history: VecDeque<f64> = VecDeque::with_capacity(SPARK_LEN + 1);

    for (step, batch) in loader.take(args.num_steps).enumerate() {
        // batch: Int64 tensor of shape [batch_size, max_seq_len]
        let n_rows = batch.size()[0];

        opt.zero_grad();
        let nll = model.batch_nll_2d(&batch);
        nll.backward();
        opt.step();

        pb.inc(1);

        if step % args.log_every == 0 {
            let nll_val: f64 = nll.double_value(&[]);
            let nll_per_seq = nll_val / n_rows as f64;

            // Update rolling history and sparkline
            history.push_back(nll_per_seq);
            if history.len() > SPARK_LEN {
                history.pop_front();
            }
            let spark = sparkline(&history);

            pb.set_message(format!("nll/seq={nll_per_seq:.2}  {spark}"));

            // println!(
            //     r#"{{"step":{step},"nll":{nll_val:.4},"nll_per_seq":{nll_per_seq:.4},"seqs":{n_rows},"tokens":{}}}"#,
            //     n_rows * args.max_seq_len as i64
            // );
        }
    }

    pb.finish_with_message("training complete");

    if let Some(path) = &args.save {
        model.save(path)?;
        eprintln!("model saved to {}", path.display());
    }

    Ok(())
}
