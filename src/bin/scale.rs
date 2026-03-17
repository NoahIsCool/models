use anyhow::{Context, Result};
use clap::Parser;
use std::path::PathBuf;

#[path = "../hmm.rs"]
mod hmm;
#[path = "../utils.rs"]
mod utils;

use hmm::HiddenMarkovModel;

#[derive(Parser)]
#[command(
    name = "hmm-scale",
    about = "Build a scaled HMM from a trained checkpoint, preserving the S/V ratio and Beta-fit emission sparsity"
)]
struct Args {
    /// Path to the trained model checkpoint (.safetensors)
    #[arg(long)]
    model: PathBuf,

    /// Number of hidden states in the scaled model
    #[arg(long)]
    num_states: i64,

    /// Where to save the scaled model (.safetensors recommended)
    #[arg(long)]
    output: PathBuf,

    /// Sparsity threshold when computing emission statistics
    #[arg(long, default_value = "1e-3")]
    threshold: f64,

    /// CUDA device index (ignored on MPS/CPU)
    #[arg(long, default_value = "0")]
    gpu: usize,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let device = utils::get_device(Some(args.gpu));

    // Peek at the checkpoint to discover S_old and V_old without loading all weights.
    let tensors = tch::Tensor::load_multi(&args.model)
        .context("failed to open checkpoint")?;
    let emission = tensors
        .iter()
        .find(|(n, _)| n == "emission")
        .map(|(_, t)| t)
        .context("no 'emission' tensor found in checkpoint")?;
    let shape = emission.size();
    let s_old = shape[0];
    let v_old = shape[1];
    let v_new =
        ((v_old as f64 * args.num_states as f64 / s_old as f64).round() as i64).max(1);

    println!("Source model : S={s_old:<6} V={v_old}");
    println!("Scaled model : S={:<6} V={v_new}", args.num_states);
    println!();

    // Load source model and print its sparsity stats.
    let mut src = HiddenMarkovModel::new(s_old, v_old, device);
    src.load(&args.model)
        .context("failed to load model weights")?;
    let src_stats = src.emission_sparsity_stats(args.threshold);
    println!(
        "Source sparsity (threshold={:.0e}):  mean={:.4}  std={:.4}  min={:.4}  max={:.4}",
        args.threshold, src_stats.mean, src_stats.std, src_stats.min, src_stats.max
    );
    println!(
        "  Beta fit: α={:.4}  β={:.4}",
        src_stats.fit.alpha, src_stats.fit.beta
    );
    println!();

    // Build the scaled model and show its own sparsity stats.
    let scaled = HiddenMarkovModel::scaled_from(&args.model, args.num_states, device)
        .context("scaled_from failed")?;
    let scaled_stats = scaled.emission_sparsity_stats(args.threshold);
    println!(
        "Scaled sparsity (threshold={:.0e}):  mean={:.4}  std={:.4}  min={:.4}  max={:.4}",
        args.threshold, scaled_stats.mean, scaled_stats.std, scaled_stats.min, scaled_stats.max
    );
    println!(
        "  Beta fit: α={:.4}  β={:.4}",
        scaled_stats.fit.alpha, scaled_stats.fit.beta
    );
    println!();

    scaled
        .save(&args.output)
        .context("failed to save scaled model")?;
    println!("Saved → {}", args.output.display());

    Ok(())
}
