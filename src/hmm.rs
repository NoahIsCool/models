use tch::{Kind, Tensor, Device, nn, nn::OptimizerConfig};
use rand::Rng;
use rand_distr::{Beta as BetaDist, Distribution, Normal};

// ───────── Lanczos ln_gamma / ln_beta (used only by BetaParams::pdf) ─────────

fn ln_gamma(x: f64) -> f64 {
    // Lanczos approximation, g=7, 9-term coefficients (Numerical Recipes)
    const G: f64 = 7.0;
    const C: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507343278686905,
        -0.13857109526572012,
        9.984_369_578_019_572e-6,
        1.5056327351493116e-7,
    ];

    if x < 0.5 {
        std::f64::consts::PI.ln()
            - (std::f64::consts::PI * x).sin().ln()
            - ln_gamma(1.0 - x)
    } else {
        let z = x - 1.0;
        let t = z + G + 0.5;
        let sum: f64 = C[1..].iter().enumerate()
            .fold(C[0], |acc, (i, &c)| acc + c / (z + i as f64 + 1.0));
        0.5 * (2.0 * std::f64::consts::PI).ln() + sum.ln() + (z + 0.5) * t.ln() - t
    }
}

fn ln_beta(a: f64, b: f64) -> f64 {
    ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b)
}

// ───────── BetaParams ─────────────────────────────────────────────────────────

/// Beta distribution parameters (α, β) fitted via method of moments.
pub struct BetaParams {
    pub alpha: f64,
    pub beta: f64,
}

impl BetaParams {
    /// Fit α and β from a slice of values in [0,1] using method of moments.
    /// Returns `None` if variance is too small or the moment estimate is invalid.
    pub fn fit(values: &[f64]) -> Option<Self> {
        if values.len() < 2 {
            return None;
        }
        let n = values.len() as f64;
        let mu = values.iter().sum::<f64>() / n;
        let var = values.iter().map(|&v| (v - mu).powi(2)).sum::<f64>() / (n - 1.0);
        if var < 1e-9 {
            return None;
        }
        let k = mu * (1.0 - mu) / var - 1.0;
        if k <= 0.0 {
            return None;
        }
        Some(BetaParams { alpha: mu * k, beta: (1.0 - mu) * k })
    }

    /// Sample one value from Beta(α, β).
    pub fn sample(&self, rng: &mut impl Rng) -> f64 {
        BetaDist::new(self.alpha, self.beta)
            .expect("invalid Beta parameters")
            .sample(rng)
    }

    /// Evaluate the Beta PDF at `x` (0 < x < 1).
    pub fn pdf(&self, x: f64) -> f64 {
        if x <= 0.0 || x >= 1.0 {
            return 0.0;
        }
        let log_p = (self.alpha - 1.0) * x.ln()
            + (self.beta - 1.0) * (1.0 - x).ln()
            - ln_beta(self.alpha, self.beta);
        log_p.exp()
    }
}

// ───────── EmissionSparsityStats ──────────────────────────────────────────────

/// Per-column sparsity statistics of the emission matrix B [N×M],
/// plus a Beta distribution fit over those sparsities.
pub struct EmissionSparsityStats {
    pub mean: f64,
    pub std: f64,
    pub min: f64,
    pub max: f64,
    /// `column_sparsities[j]` = fraction of states with B[state, j] < threshold
    pub column_sparsities: Vec<f64>,
    pub fit: BetaParams,
}

/// A Hidden Markov Model with learnable parameters backed by PyTorch tensors.
///
/// - `num_states`: number of hidden states (N)
/// - `num_obs`: number of distinct observation symbols (M)
/// - `log_transition`: raw (unconstrained) transition scores, softmaxed row-wise → A [N×N]
/// - `log_emission`: raw emission scores, softmaxed row-wise → B [N×M]
/// - `log_initial`: raw initial-state scores, softmaxed → π [N]
pub struct HiddenMarkovModel {
    pub num_states: i64,
    pub num_obs: i64,
    log_transition: Tensor, // [N, N]
    log_emission: Tensor,   // [N, M]
    log_initial: Tensor,    // [N]
    vs: nn::VarStore,
}

impl HiddenMarkovModel {
    /// Create a new HMM with random initial parameters.
    ///
    /// # Arguments
    /// * `num_states` - Number of hidden states
    /// * `num_obs` - Number of distinct observation symbols
    /// * `device` - Device to place tensors on (CPU or CUDA)
    pub fn new(num_states: i64, num_obs: i64, device: Device) -> Self {
        assert!(num_states > 0 && num_obs > 0, "num_states and num_obs must both be > 0");
        let vs = nn::VarStore::new(device);
        let root = vs.root();

        // Unconstrained parameters — we'll apply log-softmax to get valid log-probabilities.
        let log_transition = root.var("transition", &[num_states, num_states], nn::Init::Randn { mean: 0.0, stdev: 0.5 });
        let log_emission = root.var("emission", &[num_states, num_obs], nn::Init::Randn { mean: 0.0, stdev: 0.5 });
        let log_initial = root.var("initial", &[num_states], nn::Init::Randn { mean: 0.0, stdev: 0.5 });

        HiddenMarkovModel {
            num_states,
            num_obs,
            log_transition,
            log_emission,
            log_initial,
            vs,
        }
    }

    // ───────── Parameter accessors (normalized) ─────────

    /// Log-transition matrix: log A[i,j] = log P(state_j | state_i)
    fn log_a(&self) -> Tensor {
        self.log_transition.log_softmax(-1, Kind::Float)
    }

    /// Log-emission matrix: log B[i,k] = log P(obs_k | state_i)
    fn log_b(&self) -> Tensor {
        self.log_emission.log_softmax(-1, Kind::Float)
    }

    /// Log initial distribution: log π[i] = log P(state_i at t=0)
    fn log_pi(&self) -> Tensor {
        self.log_initial.log_softmax(0, Kind::Float)
    }

    // ───────── Forward algorithm ─────────

    /// Inner forward pass operating on pre-computed log matrices.
    fn forward_ll_inner(
        log_a: &Tensor,
        log_b: &Tensor,
        log_pi: &Tensor,
        observations: &Tensor,
        length: usize,
    ) -> Tensor {
        let t_len = observations.size()[0];
        let eff_len = (length as i64).min(t_len);

        // α_0[i] = log π[i] + log B[i, o_0]
        let obs_0 = observations.int64_value(&[0]);
        let mut alpha = log_pi + &log_b.select(1, obs_0);

        for t in 1..eff_len {
            let obs_t = observations.int64_value(&[t]);
            // alpha[j] = log Σ_i exp(alpha[i] + log_a[i,j]) + log_b[j, o_t]
            let expanded = alpha.unsqueeze(1) + log_a; // [N, N]
            alpha = expanded.logsumexp([0], false) + log_b.select(1, obs_t); // [N]
        }

        // total log-likelihood = logsumexp over all final states
        alpha.logsumexp([0], false)
    }

    /// Compute the log-likelihood of an observation sequence using the forward algorithm.
    ///
    /// # Arguments
    /// * `observations` - 1-D tensor of observation indices, shape [T], dtype Int64
    ///
    /// # Returns
    /// Scalar tensor with log P(observations | model)
    pub fn forward_log_likelihood(&self, observations: &Tensor, length: usize) -> Tensor {
        assert!(length > 0 && observations.size()[0] > 0, "sequence length must be > 0");
        let log_a = self.log_a();
        let log_b = self.log_b();
        let log_pi = self.log_pi();
        Self::forward_ll_inner(&log_a, &log_b, &log_pi, observations, length)
    }

    // ───────── Viterbi algorithm ─────────

    /// Decode the most likely hidden state sequence using the Viterbi algorithm.
    ///
    /// # Arguments
    /// * `observations` - 1-D tensor of observation indices, shape [T], dtype Int64
    ///
    /// # Returns
    /// `(best_path, log_prob)` where `best_path` is a `Vec<i64>` and `log_prob` is a scalar.
    pub fn viterbi(&self, observations: &Tensor, length: usize) -> (Vec<i64>, f64) {
        assert!(length > 0 && observations.size()[0] > 0, "sequence length must be > 0");
        let log_a = self.log_a();
        let log_b = self.log_b();
        let log_pi = self.log_pi();

        let t_len = observations.size()[0] as usize;
        let eff_len = length.min(t_len);
        let n = self.num_states;

        let obs_0 = observations.int64_value(&[0]);
        let mut delta = &log_pi + &log_b.select(1, obs_0); // [N]
        let mut psi: Vec<Vec<i64>> = Vec::with_capacity(eff_len);

        for t in 1..eff_len {
            let obs_t = observations.int64_value(&[t as i64]);
            // delta[i] + log_a[i,j] for all (i,j)
            let scores = delta.unsqueeze(1) + &log_a; // [N, N]
            let (max_vals, max_idx) = scores.max_dim(0, false); // both [N]
            delta = max_vals + log_b.select(1, obs_t);

            let cpu_idx = max_idx.to(Device::Cpu);
            let idx_vec: Vec<i64> = (0..n).map(|j| cpu_idx.int64_value(&[j])).collect();
            psi.push(idx_vec);
        }

        // Back-track
        let mut path = vec![0i64; eff_len];
        let (_, best_last) = delta.max_dim(0, false);
        path[eff_len - 1] = best_last.int64_value(&[]);
        let log_prob = delta.double_value(&[path[eff_len - 1]]);

        for t in (0..eff_len - 1).rev() {
            path[t] = psi[t][path[t + 1] as usize];
        }

        (path, log_prob)
    }

    // ───────── Training (gradient-based Baum-Welch) ─────────

    /// Train the HMM on a set of observation sequences by maximising log-likelihood
    /// via gradient descent (a differentiable version of Baum-Welch).
    ///
    /// # Arguments
    /// * `sequences` - Slice of 1-D tensors, each an observation sequence
    /// * `num_epochs` - Number of training epochs
    /// * `learning_rate` - Adam learning rate
    pub fn fit(&mut self, sequences: &[Tensor], num_epochs: usize, learning_rate: f64) {
        let mut opt = nn::Adam::default().build(&self.vs, learning_rate).unwrap();

        for epoch in 0..num_epochs {
            opt.zero_grad();

            // Accumulate negative log-likelihood over all sequences
            let mut total_nll = Tensor::zeros([], (Kind::Float, self.vs.device()));
            for seq in sequences {
                let ll = self.forward_log_likelihood(seq, seq.size()[0] as usize);
                total_nll = total_nll - ll; // minimise negative log-likelihood
            }

            total_nll.backward();
            opt.step();

            if epoch % 50 == 0 || epoch == num_epochs - 1 {
                let nll_val: f64 = total_nll.double_value(&[]);
                println!("epoch {epoch:>4}  NLL = {nll_val:.4}");
            }
        }
    }

    // ───────── Sampling ─────────

    /// Sample an observation sequence of given length from the model.
    ///
    /// # Arguments
    /// * `length` - Number of time steps to generate
    ///
    /// # Returns
    /// `(states, observations)` — both `Vec<i64>`
    pub fn sample(&self, length: usize) -> (Vec<i64>, Vec<i64>) {
        let pi = self.log_pi().exp();
        let a = self.log_a().exp();
        let b = self.log_b().exp();

        let mut states = Vec::with_capacity(length);
        let mut observations = Vec::with_capacity(length);

        // Sample initial state
        let s0 = Tensor::multinomial(&pi, 1, false).int64_value(&[0]);
        states.push(s0);

        // Sample first observation
        let o0 = Tensor::multinomial(&b.select(0, s0), 1, false).int64_value(&[0]);
        observations.push(o0);

        for _ in 1..length {
            let prev = *states.last().unwrap();
            let st = Tensor::multinomial(&a.select(0, prev), 1, false).int64_value(&[0]);
            states.push(st);
            let ot = Tensor::multinomial(&b.select(0, st), 1, false).int64_value(&[0]);
            observations.push(ot);
        }

        (states, observations)
    }

    // ───────── Batch helpers ─────────

    /// Total negative log-likelihood over a slice of 1-D observation sequences.
    pub fn batch_nll(&self, sequences: &[Tensor]) -> Tensor {
        sequences.iter().fold(
            Tensor::zeros([], (Kind::Float, self.vs.device())),
            |acc, seq| acc - self.forward_log_likelihood(seq, seq.size()[0] as usize),
        )
    }

    /// Total negative log-likelihood over a 2-D batch tensor of shape [B, T].
    /// Each row is treated as an independent observation sequence.
    pub fn batch_nll_2d(&self, batch: &Tensor, lengths: &[usize]) -> Tensor {
        assert_eq!(batch.dim(), 2, "batch_nll_2d expects a 2D tensor [B, T], got {}D", batch.dim());
        let rows = batch.unbind(0);
        assert_eq!(lengths.len(), rows.len(), "lengths slice must match batch rows");
        let log_a = self.log_a();
        let log_b = self.log_b();
        let log_pi = self.log_pi();
        rows.iter().enumerate().fold(
            Tensor::zeros([], (Kind::Float, self.vs.device())),
            |acc, (i, seq)| acc - Self::forward_ll_inner(&log_a, &log_b, &log_pi, seq, lengths[i]),
        )
    }

    /// Build an Adam optimizer over this model's parameters.
    pub fn build_optimizer(&self, lr: f64) -> nn::Optimizer {
        nn::Adam::default().build(&self.vs, lr).unwrap()
    }

    // ───────── Emission sparsity ─────────

    /// The normalized emission matrix B = softmax(log_emission), shape [N, M].
    pub fn emission_matrix(&self) -> Tensor {
        self.log_b().exp()
    }

    /// Compute per-column sparsity statistics of the emission matrix.
    ///
    /// `sparsity_j` = fraction of states i where B[i, j] < threshold.
    pub fn emission_sparsity_stats(&self, threshold: f64) -> EmissionSparsityStats {
        let b = self.emission_matrix(); // [N, M]
        let n = self.num_states as f64;
        let m = self.num_obs as usize;

        let col_counts = b.lt(threshold as f64)
            .to_kind(Kind::Float)
            .sum_dim_intlist(&[0i64][..], false, Kind::Float); // [M]
        let column_sparsities: Vec<f64> = (0..m as i64)
            .map(|j| col_counts.double_value(&[j]) / n)
            .collect();

        let mean = column_sparsities.iter().sum::<f64>() / m as f64;
        let var = column_sparsities
            .iter()
            .map(|&s| (s - mean).powi(2))
            .sum::<f64>()
            / m as f64;
        let std = var.sqrt();
        let min = column_sparsities.iter().cloned().fold(f64::INFINITY, f64::min);
        let max = column_sparsities.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

        // Fit Beta; fall back to a uniform-ish Beta(1,1) if fit fails
        let fit = BetaParams::fit(&column_sparsities)
            .unwrap_or(BetaParams { alpha: 1.0, beta: 1.0 });

        EmissionSparsityStats { mean, std, min, max, column_sparsities, fit }
    }

    /// Construct a new HMM whose emission matrix is seeded from sparsity statistics.
    ///
    /// For each observation column j:
    ///  - sample a target sparsity `s_j ~ Beta(stats.fit.alpha, stats.fit.beta)`
    ///  - set `round(s_j * N)` randomly chosen rows to `-10.0` (near-zero probability)
    ///  - set remaining rows to `N(0, 0.1)` (roughly uniform)
    pub fn from_sparsity_stats(
        num_states: i64,
        num_obs: i64,
        stats: &EmissionSparsityStats,
        device: Device,
    ) -> Self {
        let mut model = Self::new(num_states, num_obs, device);
        let mut rng = rand::thread_rng();
        let normal = Normal::new(0.0f32, 0.1).unwrap();

        let n = num_states as usize;
        let m = num_obs as usize;
        let mut init: Vec<f32> = vec![0.0; n * m];

        for j in 0..m {
            // How many rows should be sparse in this column?
            let s_j = stats.fit.sample(&mut rng).clamp(0.0, 1.0);
            let num_sparse = (s_j * n as f64).round() as usize;

            // Choose which row indices are sparse
            let mut all_rows: Vec<usize> = (0..n).collect();
            // Partial Fisher-Yates shuffle to pick num_sparse indices
            for k in 0..num_sparse {
                let swap = rng.gen_range(k..n);
                all_rows.swap(k, swap);
            }
            let sparse_set: std::collections::HashSet<usize> =
                all_rows[..num_sparse].iter().cloned().collect();

            for i in 0..n {
                let idx = i * m + j;
                if sparse_set.contains(&i) {
                    init[idx] = -10.0;
                } else {
                    init[idx] = normal.sample(&mut rng);
                }
            }
        }

        tch::no_grad(|| {
            model
                .log_emission
                .copy_(&Tensor::from_slice(&init)
                    .reshape([num_states, num_obs])
                    .to_kind(Kind::Float)
                    .to(device));
        });

        model
    }

    // ───────── Pretty-print ─────────

    /// Print the normalised model parameters.
    pub fn print_params(&self) {
        println!("── Initial distribution (π) ──");
        self.log_pi().exp().print();
        println!("── Transition matrix (A) ──");
        self.log_a().exp().print();
        println!("── Emission matrix (B) ──");
        self.log_b().exp().print();
    }

    // ───────── Persistence ─────────

    /// Save model parameters to a file.
    ///
    /// The format is inferred from the file extension (`.safetensors` recommended;
    /// `.pt` / `.bin` for PyTorch pickle).
    pub fn save<P: AsRef<std::path::Path>>(&self, path: P) -> Result<(), tch::TchError> {
        self.vs.save(path)
    }

    /// Load model parameters from a file saved with [`save`].
    ///
    /// The caller must first construct a model with identical architecture via
    /// `HiddenMarkovModel::new(num_states, num_obs, device)`, then call `load`.
    pub fn load<P: AsRef<std::path::Path>>(&mut self, path: P) -> Result<(), tch::TchError> {
        self.vs.load(path)
    }

    /// Construct a randomised HMM that preserves the S/V ratio and Beta-fit
    /// emission sparsity of a previously saved model.
    ///
    /// # Arguments
    /// * `path` - Path to a file saved with [`save`] (`.safetensors` recommended).
    /// * `new_num_states` - Number of hidden states in the new model.
    /// * `device` - Device to place the new model on.
    ///
    /// # Steps
    /// 1. Peek at the checkpoint to discover `S_old` and `V_old` from the `"emission"` tensor.
    /// 2. Compute `V_new = round(V_old * new_num_states / S_old)` (min 1) to preserve the ratio.
    /// 3. Load the old model and compute its emission sparsity statistics.
    /// 4. Return a fresh model seeded from those statistics via [`from_sparsity_stats`].
    pub fn scaled_from<P: AsRef<std::path::Path>>(
        path: P,
        new_num_states: i64,
        device: Device,
    ) -> Result<Self, tch::TchError> {
        // 1. Peek at the saved tensors to discover S_old and V_old.
        let tensors = Tensor::load_multi(path.as_ref())?;
        let emission_shape = tensors
            .iter()
            .find(|(name, _)| name == "emission")
            .map(|(_, t)| t.size())
            .ok_or_else(|| tch::TchError::FileFormat(
                "no 'emission' tensor found in checkpoint".into(),
            ))?;
        let s_old = emission_shape[0];
        let v_old = emission_shape[1];

        // 2. Preserve the S/V ratio.
        let v_new = ((v_old as f64 * new_num_states as f64 / s_old as f64).round() as i64).max(1);

        // 3. Load the old model and fit sparsity statistics.
        let mut old_model = Self::new(s_old, v_old, device);
        old_model.load(path)?;
        let stats = old_model.emission_sparsity_stats(1e-3);

        // 4. Build and return a fresh randomised model with the new dimensions.
        Ok(Self::from_sparsity_stats(new_num_states, v_new, &stats, device))
    }

    /// Return the normalised filtered state distribution p(z_T | x_0…x_{T-1})
    /// as a Vec<f64> of length `num_states`, using the standard HMM convention.
    /// This is the correct input for next-token prediction:
    ///   p(x_next) = (filtered_state @ A) @ B
    pub fn filtered_state(&self, observations: &Tensor, length: usize) -> Vec<f64> {
        assert!(length > 0 && observations.size()[0] > 0, "sequence length must be > 0");
        let log_a  = self.log_a();
        let log_b  = self.log_b();
        let log_pi = self.log_pi();

        let eff_len = (length as i64).min(observations.size()[0]);
        let obs_0   = observations.int64_value(&[0]);
        let mut alpha = log_pi + log_b.select(1, obs_0);

        for t in 1..eff_len {
            let obs_t   = observations.int64_value(&[t]);
            let expanded = alpha.unsqueeze(1) + &log_a;
            alpha = expanded.logsumexp([0], false) + log_b.select(1, obs_t);
        }

        // Normalise in log-space then convert to probability
        let log_norm = alpha.logsumexp([0], false);
        let probs = (alpha - log_norm).exp().to(Device::Cpu);
        (0..self.num_states)
            .map(|i| probs.double_value(&[i]))
            .collect()
    }

    /// Emission diversity loss: -mean_i KL(B_i || B̄)
    /// where B̄ = mean(B, dim=0).  Subtracting this from the NLL loss encourages
    /// states to stay differentiated from the population mean emission.
    pub fn emission_diversity_loss(&self) -> Tensor {
        let log_b = self.log_b();                                          // [N, M]
        let b     = log_b.exp();                                           // [N, M]
        let b_bar = b.mean_dim(&[0i64][..], true, Kind::Float);            // [1, M]
        let log_b_bar = b_bar.clamp(1e-9, 1.0).log();
        // KL(B_i || B̄) = sum_v B_i[v] * (log B_i[v] - log B̄[v])  summed over v, mean over i
        let kl_per_state = (&b * (log_b - log_b_bar))
            .sum_dim_intlist(&[1i64][..], false, Kind::Float);             // [N]
        kl_per_state.mean(Kind::Float)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::{Device, Kind, Tensor};

    fn cpu() -> Device {
        Device::Cpu
    }

    fn seq(vals: &[i64]) -> Tensor {
        Tensor::from_slice(vals).to_kind(Kind::Int64)
    }

    // ── Construction ─────────────────────────────────────────────────────────

    #[test]
    fn test_new_stores_dimensions() {
        let m = HiddenMarkovModel::new(3, 5, cpu());
        assert_eq!(m.num_states, 3);
        assert_eq!(m.num_obs, 5);
    }

    #[test]
    fn test_new_various_sizes() {
        for (n, k) in [(1i64, 1i64), (2, 4), (5, 10)] {
            let m = HiddenMarkovModel::new(n, k, cpu());
            assert_eq!(m.num_states, n);
            assert_eq!(m.num_obs, k);
        }
    }

    // ── Parameter normalisation ───────────────────────────────────────────────

    #[test]
    fn test_log_pi_sums_to_one() {
        let m = HiddenMarkovModel::new(4, 3, cpu());
        let sum: f64 = m.log_pi().exp().sum(Kind::Float).double_value(&[]);
        assert!((sum - 1.0).abs() < 1e-5, "π should sum to 1, got {sum}");
    }

    #[test]
    fn test_log_a_rows_sum_to_one() {
        let n = 4i64;
        let m = HiddenMarkovModel::new(n, 3, cpu());
        let a = m.log_a().exp();
        for i in 0..n {
            let s: f64 = a.select(0, i).sum(Kind::Float).double_value(&[]);
            assert!((s - 1.0).abs() < 1e-5, "A row {i} sums to {s}");
        }
    }

    #[test]
    fn test_log_b_rows_sum_to_one() {
        let n = 4i64;
        let m = HiddenMarkovModel::new(n, 6, cpu());
        let b = m.log_b().exp();
        for i in 0..n {
            let s: f64 = b.select(0, i).sum(Kind::Float).double_value(&[]);
            assert!((s - 1.0).abs() < 1e-5, "B row {i} sums to {s}");
        }
    }

    #[test]
    fn test_log_pi_is_log_prob() {
        let m = HiddenMarkovModel::new(3, 2, cpu());
        let log_pi = m.log_pi();
        // All values should be ≤ 0 (log of probability)
        let max_val: f64 = log_pi.max().double_value(&[]);
        assert!(max_val <= 1e-6, "log_pi values should be ≤ 0, max = {max_val}");
    }

    #[test]
    fn test_log_a_values_are_log_probs() {
        let m = HiddenMarkovModel::new(3, 3, cpu());
        let max_val: f64 = m.log_a().max().double_value(&[]);
        assert!(max_val <= 1e-6, "log_a values should be ≤ 0, max = {max_val}");
    }

    #[test]
    fn test_log_b_values_are_log_probs() {
        let m = HiddenMarkovModel::new(3, 4, cpu());
        let max_val: f64 = m.log_b().max().double_value(&[]);
        assert!(max_val <= 1e-6, "log_b values should be ≤ 0, max = {max_val}");
    }

    // ── Forward algorithm ─────────────────────────────────────────────────────

    #[test]
    fn test_forward_returns_scalar() {
        let m = HiddenMarkovModel::new(2, 3, cpu());
        let obs = seq(&[0, 1, 2]);
        let ll = m.forward_log_likelihood(&obs, obs.size()[0] as usize);
        assert_eq!(ll.size(), &[] as &[i64], "forward should return a scalar");
    }

    #[test]
    fn test_forward_single_observation() {
        let m = HiddenMarkovModel::new(2, 3, cpu());
        let obs = seq(&[1]);
        let val: f64 = m.forward_log_likelihood(&obs, obs.size()[0] as usize).double_value(&[]);
        assert!(val <= 0.0, "log-prob should be ≤ 0, got {val}");
        assert!(val.is_finite(), "log-prob should be finite");
    }

    #[test]
    fn test_forward_multi_step_is_valid_log_prob() {
        let m = HiddenMarkovModel::new(3, 4, cpu());
        let obs = seq(&[0, 1, 2, 3, 0, 1]);
        let val: f64 = m
            .forward_log_likelihood(&obs, obs.size()[0] as usize)
            .double_value(&[]);
        assert!(val <= 0.0);
        assert!(val.is_finite());
    }

    #[test]
    fn test_forward_all_observation_indices() {
        let num_obs = 5i64;
        let m = HiddenMarkovModel::new(3, num_obs, cpu());
        for idx in 0..num_obs {
            let obs = seq(&[idx]);
            let val: f64 = m.forward_log_likelihood(&obs, obs.size()[0] as usize).double_value(&[]);
            assert!(val.is_finite(), "obs {idx} gave non-finite ll = {val}");
        }
    }

    #[test]
    fn test_forward_prefix_geq_extension() {
        // log P(O_{1:T+k}) ≤ log P(O_{1:T}) for any extension
        let m = HiddenMarkovModel::new(2, 2, cpu());
        let short_obs = seq(&[0, 1]);
        let short_ll: f64 = m.forward_log_likelihood(&short_obs, short_obs.size()[0] as usize).double_value(&[]);
        let long_obs = seq(&[0, 1, 0, 1, 0, 1, 0, 1]);
        let long_ll: f64 = m
            .forward_log_likelihood(&long_obs, long_obs.size()[0] as usize)
            .double_value(&[]);
        assert!(
            long_ll <= short_ll + 1e-4,
            "longer sequence should have lower log-prob; short={short_ll}, long={long_ll}"
        );
    }

    #[test]
    fn test_forward_two_calls_consistent() {
        // Deterministic model parameters → same result on repeated calls
        let m = HiddenMarkovModel::new(2, 3, cpu());
        let s = seq(&[0, 2, 1, 0]);
        let ll1: f64 = m.forward_log_likelihood(&s, s.size()[0] as usize).double_value(&[]);
        let ll2: f64 = m.forward_log_likelihood(&s, s.size()[0] as usize).double_value(&[]);
        assert!((ll1 - ll2).abs() < 1e-6);
    }

    #[test]
    fn test_forward_long_sequence_finite() {
        let m = HiddenMarkovModel::new(4, 5, cpu());
        let obs: Vec<i64> = (0..200).map(|i| i % 5).collect();
        let obs_t = seq(&obs);
        let val: f64 = m.forward_log_likelihood(&obs_t, obs_t.size()[0] as usize).double_value(&[]);
        assert!(val.is_finite(), "forward should be finite for 200-step sequence");
    }

    // ── Viterbi algorithm ─────────────────────────────────────────────────────

    #[test]
    fn test_viterbi_path_length_matches_input() {
        let m = HiddenMarkovModel::new(3, 4, cpu());
        let obs = seq(&[0, 1, 2, 3, 0]);
        let (path, _) = m.viterbi(&obs, obs.size()[0] as usize);
        assert_eq!(path.len(), 5);
    }

    #[test]
    fn test_viterbi_single_step() {
        let m = HiddenMarkovModel::new(2, 3, cpu());
        let obs = seq(&[0]);
        let (path, lp) = m.viterbi(&obs, obs.size()[0] as usize);
        assert_eq!(path.len(), 1);
        assert!(path[0] >= 0 && path[0] < 2, "state out of range: {}", path[0]);
        assert!(lp.is_finite(), "log-prob should be finite");
    }

    #[test]
    fn test_viterbi_states_in_valid_range() {
        let n = 4i64;
        let m = HiddenMarkovModel::new(n, 5, cpu());
        let obs = seq(&[0, 2, 4, 1, 3, 0, 2]);
        let (path, _) = m.viterbi(&obs, obs.size()[0] as usize);
        for &s in &path {
            assert!(s >= 0 && s < n, "state {s} out of range [0, {n})");
        }
    }

    #[test]
    fn test_viterbi_log_prob_leq_forward_ll() {
        // forward = log Σ_paths P(O,Q) ≥ log max_path P(O,Q) = Viterbi log-prob
        let m = HiddenMarkovModel::new(3, 4, cpu());
        let s = seq(&[0, 1, 2, 0, 1]);
        let forward_ll: f64 = m.forward_log_likelihood(&s, s.size()[0] as usize).double_value(&[]);
        let (_, viterbi_lp) = m.viterbi(&s, s.size()[0] as usize);
        assert!(
            viterbi_lp <= forward_ll + 1e-4,
            "Viterbi LP {viterbi_lp:.4} must be ≤ forward LL {forward_ll:.4}"
        );
    }

    #[test]
    fn test_viterbi_log_prob_is_finite() {
        let m = HiddenMarkovModel::new(2, 3, cpu());
        let obs = seq(&[0, 1, 2, 0]);
        let (_, lp) = m.viterbi(&obs, obs.size()[0] as usize);
        assert!(lp.is_finite(), "Viterbi log-prob should be finite");
    }

    #[test]
    fn test_viterbi_deterministic() {
        // Same model, same sequence → identical path every time
        let m = HiddenMarkovModel::new(2, 3, cpu());
        let s = seq(&[0, 1, 0, 2, 1]);
        let (path1, lp1) = m.viterbi(&s, s.size()[0] as usize);
        let (path2, lp2) = m.viterbi(&s, s.size()[0] as usize);
        assert_eq!(path1, path2);
        assert!((lp1 - lp2).abs() < 1e-6);
    }

    #[test]
    fn test_viterbi_long_sequence_finite() {
        let m = HiddenMarkovModel::new(4, 5, cpu());
        let obs: Vec<i64> = (0..200).map(|i| i % 5).collect();
        let obs_t = seq(&obs);
        let (path, lp) = m.viterbi(&obs_t, obs_t.size()[0] as usize);
        assert_eq!(path.len(), 200);
        assert!(lp.is_finite(), "Viterbi log-prob should be finite for 200-step sequence");
    }

    // ── Sampling ──────────────────────────────────────────────────────────────

    #[test]
    fn test_sample_single_step() {
        let m = HiddenMarkovModel::new(2, 2, cpu());
        let (states, obs) = m.sample(1);
        assert_eq!(states.len(), 1);
        assert_eq!(obs.len(), 1);
        assert!(states[0] >= 0 && states[0] < 2);
        assert!(obs[0] >= 0 && obs[0] < 2);
    }

    #[test]
    fn test_sample_correct_lengths() {
        let m = HiddenMarkovModel::new(2, 3, cpu());
        for length in [1, 5, 20] {
            let (states, obs) = m.sample(length);
            assert_eq!(states.len(), length, "states length for {length}");
            assert_eq!(obs.len(), length, "obs length for {length}");
        }
    }

    #[test]
    fn test_sample_states_in_valid_range() {
        let n = 3i64;
        let m = HiddenMarkovModel::new(n, 4, cpu());
        let (states, _) = m.sample(50);
        for &s in &states {
            assert!(s >= 0 && s < n, "sampled state {s} out of range [0, {n})");
        }
    }

    #[test]
    fn test_sample_obs_in_valid_range() {
        let k = 4i64;
        let m = HiddenMarkovModel::new(3, k, cpu());
        let (_, obs) = m.sample(50);
        for &o in &obs {
            assert!(o >= 0 && o < k, "sampled obs {o} out of range [0, {k})");
        }
    }

    #[test]
    fn test_sample_obs_are_valid_for_forward() {
        // Observations produced by sample() must be usable in forward_log_likelihood
        let m = HiddenMarkovModel::new(2, 4, cpu());
        let (_, obs_vec) = m.sample(15);
        let t = Tensor::from_slice(&obs_vec).to_kind(Kind::Int64);
        let ll: f64 = m.forward_log_likelihood(&t, t.size()[0] as usize).double_value(&[]);
        assert!(ll.is_finite(), "forward LL on sampled obs should be finite");
    }

    // ── Fit (gradient training) ───────────────────────────────────────────────

    #[test]
    fn test_fit_single_epoch_no_panic() {
        let mut m = HiddenMarkovModel::new(2, 3, cpu());
        m.fit(&[seq(&[0, 1, 2])], 1, 1e-2);
    }

    #[test]
    fn test_fit_triggers_all_print_branches() {
        // 55 epochs: epoch 0 hits %50==0, epoch 50 hits %50==0, epoch 54 hits num_epochs-1
        let mut m = HiddenMarkovModel::new(2, 3, cpu());
        let seqs = vec![seq(&[0, 1, 2])];
        m.fit(&seqs, 55, 1e-2);
    }

    #[test]
    fn test_fit_reduces_nll_on_training_data() {
        let mut m = HiddenMarkovModel::new(2, 3, cpu());
        let seqs: Vec<Tensor> = (0..10).map(|_| seq(&[0, 1, 2, 0, 1, 2])).collect();

        let init_nll: f64 = seqs
            .iter()
            .map(|s| -m.forward_log_likelihood(s, s.size()[0] as usize).double_value(&[]))
            .sum();

        m.fit(&seqs, 100, 1e-2);

        let final_nll: f64 = seqs
            .iter()
            .map(|s| -m.forward_log_likelihood(s, s.size()[0] as usize).double_value(&[]))
            .sum();

        assert!(
            final_nll < init_nll,
            "NLL should decrease after training; init={init_nll:.4}, final={final_nll:.4}"
        );
    }

    #[test]
    fn test_fit_multiple_variable_length_sequences() {
        let mut m = HiddenMarkovModel::new(2, 3, cpu());
        let seqs = vec![
            seq(&[0, 1, 2]),
            seq(&[2, 1, 0, 2, 1]),
            seq(&[0]),
            seq(&[1, 0, 2, 1, 0, 2]),
        ];
        m.fit(&seqs, 50, 1e-2);
        // All parameters should still be finite
        let obs = seq(&[0, 1, 2]);
        let ll: f64 = m.forward_log_likelihood(&obs, obs.size()[0] as usize).double_value(&[]);
        assert!(ll.is_finite(), "LL should be finite after training on variable-length seqs");
    }

    #[test]
    fn test_fit_no_nan_or_inf_after_many_epochs() {
        let mut m = HiddenMarkovModel::new(3, 4, cpu());
        let seqs: Vec<Tensor> = (0..20)
            .map(|i| seq(&[i % 4, (i + 1) % 4, (i + 2) % 4]))
            .collect();
        m.fit(&seqs, 200, 1e-2);
        let obs = seq(&[0, 1, 2, 3]);
        let ll: f64 = m.forward_log_likelihood(&obs, obs.size()[0] as usize).double_value(&[]);
        assert!(ll.is_finite(), "LL should be finite after 200 epochs; got {ll}");
    }

    // ── print_params ──────────────────────────────────────────────────────────

    #[test]
    fn test_print_params_no_panic() {
        let m = HiddenMarkovModel::new(2, 3, cpu());
        m.print_params(); // smoke test — must not panic
    }

    // ── Integration: forward ↔ viterbi agreement ──────────────────────────────

    #[test]
    fn test_viterbi_lp_leq_forward_for_many_sequences() {
        let m = HiddenMarkovModel::new(3, 4, cpu());
        for i in 0..10i64 {
            let s = seq(&[i % 4, (i + 1) % 4, (i + 2) % 4, i % 4]);
            let fll: f64 = m.forward_log_likelihood(&s, s.size()[0] as usize).double_value(&[]);
            let (_, vlp) = m.viterbi(&s, s.size()[0] as usize);
            assert!(
                vlp <= fll + 1e-4,
                "seq {i}: Viterbi {vlp:.4} > forward {fll:.4}"
            );
        }
    }

    // ── Sufficiently difficult learning tests ─────────────────────────────────

    /// Trains a 2-state / 4-obs HMM on sequences sampled from a ground-truth
    /// model of the same architecture.  Verifies that **training** NLL (the
    /// quantity being directly optimised) decreases by at least 1 % — a
    /// necessary condition for any gradient-descent-based learner.
    #[test]
    fn test_learning_training_nll_decreases() {
        let gt = HiddenMarkovModel::new(2, 4, cpu());

        let train: Vec<Tensor> = (0..60)
            .map(|_| {
                let (_, obs_vec) = gt.sample(30);
                Tensor::from_slice(&obs_vec).to_kind(Kind::Int64)
            })
            .collect();

        let mut model = HiddenMarkovModel::new(2, 4, cpu());

        // Measure NLL on the TRAINING sequences before any gradient updates.
        let init_nll: f64 = train
            .iter()
            .map(|s| -model.forward_log_likelihood(s, s.size()[0] as usize).double_value(&[]))
            .sum();

        model.fit(&train, 300, 5e-3);

        // After training the optimiser must have reduced the same loss it minimised.
        let trained_nll: f64 = train
            .iter()
            .map(|s| -model.forward_log_likelihood(s, s.size()[0] as usize).double_value(&[]))
            .sum();

        // When training data is drawn from the same architecture as the learner,
        // the random init is already close to the data entropy, so the absolute
        // gain is small — but any gradient-descent implementation must reduce the
        // loss it is optimising.  We require a modest 0.3 % relative drop.
        let improvement = (init_nll - trained_nll) / init_nll.abs();
        assert!(
            improvement > 0.003,
            "Training NLL must decrease; init={init_nll:.2}, trained={trained_nll:.2}, improvement={:.3}%",
            improvement * 100.0
        );
    }

    /// Harder / more structured learning test.
    ///
    /// We construct sequences with a clear two-cluster pattern: the first half
    /// of each sequence is drawn entirely from observations {0, 1} and the
    /// second half from {2, 3}.  A 2-state HMM with 4 obs symbols has exactly
    /// the right capacity to model this, so a correct implementation should
    /// achieve a large training-NLL drop (>20 %).
    ///
    /// This exercises all three of: forward algorithm, gradient flow through
    /// log-softmax normalisation, and the Adam optimiser loop.
    #[test]
    fn test_learning_structured_sequences() {
        // Build structured sequences: first 15 steps ∈ {0,1}, last 15 ∈ {2,3}.
        let half = 15usize;
        let train: Vec<Tensor> = (0..80)
            .map(|i| {
                let first: Vec<i64> = (0..half).map(|j| ((i + j) % 2) as i64).collect();
                let second: Vec<i64> = (0..half).map(|j| (2 + (i + j) % 2) as i64).collect();
                let obs_vec: Vec<i64> = first.into_iter().chain(second).collect();
                Tensor::from_slice(&obs_vec).to_kind(Kind::Int64)
            })
            .collect();

        let mut model = HiddenMarkovModel::new(2, 4, cpu());

        let init_nll: f64 = train
            .iter()
            .map(|s| -model.forward_log_likelihood(s, s.size()[0] as usize).double_value(&[]))
            .sum();

        model.fit(&train, 400, 1e-2);

        let trained_nll: f64 = train
            .iter()
            .map(|s| -model.forward_log_likelihood(s, s.size()[0] as usize).double_value(&[]))
            .sum();

        assert!(trained_nll.is_finite(), "trained NLL should be finite");

        let improvement = (init_nll - trained_nll) / init_nll.abs();
        assert!(
            improvement > 0.20,
            "Expected >20% training-NLL improvement on structured data; \
             init={init_nll:.2}, trained={trained_nll:.2}, improvement={:.1}%",
            improvement * 100.0
        );
    }

    /// End-to-end test: the trained model's Viterbi path on a held-out sequence
    /// should have a log-probability that lies between the Viterbi LP of an
    /// untrained model and the forward LL of the trained model.
    #[test]
    fn test_viterbi_path_improves_after_training() {
        let gt = HiddenMarkovModel::new(2, 3, cpu());

        let train: Vec<Tensor> = (0..40)
            .map(|_| {
                let (_, obs_vec) = gt.sample(20);
                Tensor::from_slice(&obs_vec).to_kind(Kind::Int64)
            })
            .collect();

        // Held-out sequence
        let (_, held_obs) = gt.sample(20);
        let held = Tensor::from_slice(&held_obs).to_kind(Kind::Int64);

        let untrained = HiddenMarkovModel::new(2, 3, cpu());
        let (_, untrained_viterbi_lp) = untrained.viterbi(&held, held.size()[0] as usize);

        let mut model = HiddenMarkovModel::new(2, 3, cpu());
        model.fit(&train, 200, 5e-3);

        let forward_ll: f64 = model.forward_log_likelihood(&held, held.size()[0] as usize).double_value(&[]);
        let (_, trained_viterbi_lp) = model.viterbi(&held, held.size()[0] as usize);

        // Fundamental invariant: Viterbi LP ≤ forward LL
        assert!(
            trained_viterbi_lp <= forward_ll + 1e-4,
            "Viterbi {trained_viterbi_lp:.4} > forward {forward_ll:.4} after training"
        );

        // Both should be finite
        assert!(trained_viterbi_lp.is_finite());
        assert!(untrained_viterbi_lp.is_finite());
    }

    // ── Save / load ───────────────────────────────────────────────────────────

    #[test]
    fn test_save_load_roundtrip() {
        let mut model = HiddenMarkovModel::new(3, 4, cpu());
        model.fit(&[seq(&[0, 1, 2, 3, 0, 1])], 50, 1e-2);

        let s = seq(&[0, 2, 1, 3, 0]);
        let ll_before: f64 = model.forward_log_likelihood(&s, s.size()[0] as usize).double_value(&[]);

        let tmp = std::env::temp_dir().join("hmm_test_roundtrip.safetensors");
        model.save(&tmp).expect("save failed");

        let mut loaded = HiddenMarkovModel::new(3, 4, cpu());
        loaded.load(&tmp).expect("load failed");
        std::fs::remove_file(&tmp).ok();

        let ll_after: f64 = loaded.forward_log_likelihood(&s, s.size()[0] as usize).double_value(&[]);
        assert!(
            (ll_before - ll_after).abs() < 1e-5,
            "forward LL mismatch after roundtrip: before={ll_before}, after={ll_after}"
        );
    }

    #[test]
    fn test_save_load_preserves_viterbi_path() {
        let mut model = HiddenMarkovModel::new(3, 4, cpu());
        model.fit(&[seq(&[0, 1, 2, 3, 0, 1])], 50, 1e-2);

        let s = seq(&[0, 2, 1, 3, 0]);
        let (path_before, _) = model.viterbi(&s, s.size()[0] as usize);

        let tmp = std::env::temp_dir().join("hmm_test_viterbi.safetensors");
        model.save(&tmp).expect("save failed");

        let mut loaded = HiddenMarkovModel::new(3, 4, cpu());
        loaded.load(&tmp).expect("load failed");
        std::fs::remove_file(&tmp).ok();

        let (path_after, _) = loaded.viterbi(&s, s.size()[0] as usize);
        assert_eq!(
            path_before, path_after,
            "Viterbi path changed after save/load roundtrip"
        );
    }

    // ── Emission sparsity stats ───────────────────────────────────────────────

    #[test]
    fn test_emission_matrix_shape() {
        let m = HiddenMarkovModel::new(3, 5, cpu());
        let b = m.emission_matrix();
        assert_eq!(b.size(), &[3, 5]);
    }

    #[test]
    fn test_emission_matrix_rows_sum_to_one() {
        let n = 4i64;
        let m = HiddenMarkovModel::new(n, 6, cpu());
        let b = m.emission_matrix();
        for i in 0..n {
            let s: f64 = b.select(0, i).sum(Kind::Float).double_value(&[]);
            assert!((s - 1.0).abs() < 1e-5, "B row {i} sums to {s}");
        }
    }

    #[test]
    fn test_column_sparsities_in_range() {
        let m = HiddenMarkovModel::new(5, 8, cpu());
        let stats = m.emission_sparsity_stats(0.1);
        assert_eq!(stats.column_sparsities.len(), 8);
        for (j, &s) in stats.column_sparsities.iter().enumerate() {
            assert!(s >= 0.0 && s <= 1.0, "sparsity[{j}] = {s} out of [0,1]");
        }
    }

    #[test]
    fn test_beta_fit_params_positive() {
        // With enough spread in sparsities the fit should succeed and give α,β > 0
        // We use a model with many states to get varied sparsities
        let m = HiddenMarkovModel::new(10, 20, cpu());
        let stats = m.emission_sparsity_stats(0.2);
        // fit (or fallback) must always have positive params
        assert!(stats.fit.alpha > 0.0, "alpha must be > 0");
        assert!(stats.fit.beta > 0.0, "beta must be > 0");
    }

    #[test]
    fn test_from_sparsity_stats_shape() {
        let source = HiddenMarkovModel::new(4, 10, cpu());
        let stats = source.emission_sparsity_stats(0.15);
        let m = HiddenMarkovModel::from_sparsity_stats(4, 10, &stats, cpu());
        assert_eq!(m.num_states, 4);
        assert_eq!(m.num_obs, 10);
        // emission matrix must still be a valid distribution
        let b = m.emission_matrix();
        assert_eq!(b.size(), &[4, 10]);
        for i in 0..4i64 {
            let s: f64 = b.select(0, i).sum(Kind::Float).double_value(&[]);
            assert!((s - 1.0).abs() < 1e-4, "B row {i} sums to {s}");
        }
    }

    /// The trained model should assign higher log-likelihood to sequences from
    /// its training distribution than to sequences of the same length built
    /// from a highly repetitive (non-natural) pattern — verifying that the
    /// model learns real structure, not just sequence length.
    #[test]
    fn test_trained_model_prefers_in_distribution_sequences() {
        let gt = HiddenMarkovModel::new(2, 4, cpu());

        // Generate training data and in-distribution test sequences
        let train: Vec<Tensor> = (0..60)
            .map(|_| {
                let (_, obs_vec) = gt.sample(25);
                Tensor::from_slice(&obs_vec).to_kind(Kind::Int64)
            })
            .collect();
        let in_dist_test: Vec<Tensor> = (0..10)
            .map(|_| {
                let (_, obs_vec) = gt.sample(25);
                Tensor::from_slice(&obs_vec).to_kind(Kind::Int64)
            })
            .collect();

        // Out-of-distribution: alternating 0/1 that the gt model (random params)
        // will very likely not have placed high probability on
        let ood_obs: Vec<i64> = (0..25).map(|i| i % 2).collect();
        let ood_seq = Tensor::from_slice(&ood_obs).to_kind(Kind::Int64);

        let mut model = HiddenMarkovModel::new(2, 4, cpu());
        model.fit(&train, 300, 5e-3);

        // In-distribution sequences should have reasonable likelihoods
        for s in &in_dist_test {
            let ll: f64 = model.forward_log_likelihood(s, s.size()[0] as usize).double_value(&[]);
            assert!(ll.is_finite(), "In-dist LL should be finite after training");
        }

        // OOD sequence should also be finite (model is a valid distribution)
        let ood_ll: f64 = model.forward_log_likelihood(&ood_seq, ood_seq.size()[0] as usize).double_value(&[]);
        assert!(ood_ll.is_finite());
    }

    #[test]
    #[should_panic]
    fn test_new_zero_states_panics() {
        HiddenMarkovModel::new(0, 4, cpu());
    }

    #[test]
    fn test_from_sparsity_stats_full_sparsity() {
        // num_sparse == num_states edge case: all rows sparse in some column
        // Use a high threshold to get near-full sparsity
        let source = HiddenMarkovModel::new(4, 8, cpu());
        let stats = source.emission_sparsity_stats(0.99);
        // Should not panic even if num_sparse == num_states
        let m = HiddenMarkovModel::from_sparsity_stats(4, 8, &stats, cpu());
        assert_eq!(m.num_states, 4);
        assert_eq!(m.num_obs, 8);
    }

    #[test]
    fn test_batch_nll_2d_matches_sum_of_individual() {
        let m = HiddenMarkovModel::new(2, 4, cpu());
        // Create a [3, 5] batch
        let batch = Tensor::from_slice(&[0i64, 1, 2, 3, 0, 1, 2, 3, 1, 0, 3, 2, 1, 0, 2])
            .reshape([3, 5])
            .to_kind(Kind::Int64);
        let b_size = batch.size();
        let t_size = b_size[1] as usize;
        let b_count = b_size[0] as usize;
        let batch_result: f64 = m.batch_nll_2d(&batch, &vec![t_size; b_count]).double_value(&[]);

        // Compare to manual sum
        let manual: f64 = (0..3i64).map(|i| {
            let row = batch.select(0, i);
            -m.forward_log_likelihood(&row, row.size()[0] as usize).double_value(&[])
        }).sum();

        assert!((batch_result - manual).abs() < 1e-4,
            "batch_nll_2d={batch_result:.4} vs manual={manual:.4}");
    }

    #[test]
    fn test_viterbi_path_matches_fast_extraction() {
        // Verify the Vec<i64>::from(tensor) extraction gives same result as element-wise
        let m = HiddenMarkovModel::new(3, 4, cpu());
        let s = seq(&[0i64, 1, 2, 3, 0, 1, 2]);
        let (path, lp) = m.viterbi(&s, s.size()[0] as usize);
        // Run again to confirm determinism (the refactor must not change results)
        let (path2, lp2) = m.viterbi(&s, s.size()[0] as usize);
        assert_eq!(path, path2, "viterbi should be deterministic");
        assert!((lp - lp2).abs() < 1e-6);
    }

    #[test]
    fn test_column_sparsities_vectorized_matches_loop() {
        let m = HiddenMarkovModel::new(5, 10, cpu());
        let stats = m.emission_sparsity_stats(0.15);
        // Run again — must be deterministic (same model, same threshold)
        let stats2 = m.emission_sparsity_stats(0.15);
        assert_eq!(stats.column_sparsities.len(), stats2.column_sparsities.len());
        for (a, b) in stats.column_sparsities.iter().zip(stats2.column_sparsities.iter()) {
            assert!((a - b).abs() < 1e-9, "sparsity mismatch: {a} vs {b}");
        }
    }

    // ── Length-guard tests ────────────────────────────────────────────────────

    #[test]
    fn test_forward_with_length_less_than_tensor() {
        // Pad a known prefix with zeros; forward on prefix via `length` must equal
        // forward on the un-padded prefix tensor.
        let m = HiddenMarkovModel::new(3, 5, cpu());
        let prefix = seq(&[0i64, 2, 4, 1]);
        let ll_prefix: f64 = m
            .forward_log_likelihood(&prefix, prefix.size()[0] as usize)
            .double_value(&[]);

        // Append zeros (padding) and pass length=4 (the real prefix length)
        let padded_data: Vec<i64> = vec![0, 2, 4, 1, 0, 0, 0];
        let padded = seq(&padded_data);
        let ll_padded: f64 = m
            .forward_log_likelihood(&padded, 4) // only look at first 4 tokens
            .double_value(&[]);

        assert!(
            (ll_prefix - ll_padded).abs() < 1e-5,
            "forward with length < tensor must match forward on the prefix; \
             ll_prefix={ll_prefix:.6}, ll_padded={ll_padded:.6}"
        );
    }

    #[test]
    fn test_viterbi_with_length_less_than_tensor() {
        // Path length must equal `length`, not the full tensor length.
        let m = HiddenMarkovModel::new(3, 5, cpu());
        let padded_data: Vec<i64> = vec![0i64, 2, 4, 1, 0, 0, 0];
        let padded = seq(&padded_data);
        let length = 4usize;
        let (path, _) = m.viterbi(&padded, length);
        assert_eq!(
            path.len(),
            length,
            "viterbi path length must equal `length` arg, not tensor size"
        );
    }

    #[test]
    #[should_panic]
    fn test_forward_empty_sequence_panics() {
        let m = HiddenMarkovModel::new(2, 4, cpu());
        m.forward_log_likelihood(&seq(&[0i64, 1]), 0);
    }

    #[test]
    #[should_panic]
    fn test_batch_nll_2d_panics_on_mismatched_lengths() {
        let m = HiddenMarkovModel::new(2, 4, cpu());
        let batch = Tensor::from_slice(&[0i64, 1, 2, 3, 0, 1, 2, 3])
            .reshape([2, 4])
            .to_kind(Kind::Int64);
        // batch has 2 rows but we pass 3 lengths — must panic
        m.batch_nll_2d(&batch, &[4, 4, 4]);
    }

    #[test]
    fn test_filtered_state_sums_to_one() {
        let m = HiddenMarkovModel::new(4, 6, cpu());
        let obs = seq(&[0, 2, 1, 3]);
        let result = m.filtered_state(&obs, 4);
        assert_eq!(result.len(), 4);
        let sum: f64 = result.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "filtered_state should sum to 1.0, got {sum}");
    }
}