pub mod hmm;
pub mod utils;

use hmm::HiddenMarkovModel;
use tch::{Device, Kind, Tensor};

fn main() {
    let device = Device::Cpu;

    // ── Create a "ground-truth" HMM, sample training data ──
    println!("=== Generating training data from a ground-truth HMM ===\n");
    let gt = HiddenMarkovModel::new(2, 3, device);
    gt.print_params();

    let sequences: Vec<Tensor> = (0..50)
        .map(|_| {
            let (_, obs) = gt.sample(20);
            Tensor::from_slice(&obs)
                .to_kind(Kind::Int64)
                .to_device(device)
        })
        .collect();

    // ── Train a fresh HMM to recover the parameters ──
    println!("\n=== Training a new HMM ===\n");
    let mut model = HiddenMarkovModel::new(2, 3, device);
    model.fit(&sequences, 300, 1e-2);

    println!("\n=== Learned parameters ===");
    model.print_params();

    // ── Viterbi decoding on one sequence ──
    let test_seq = &sequences[0];
    let (path, log_prob) = model.viterbi(test_seq);
    println!(
        "\nObservations: {:?}",
        Vec::<i64>::try_from(test_seq).unwrap()
    );
    println!("Viterbi path: {path:?}");
    println!("Log-prob:     {log_prob:.4}");
}
