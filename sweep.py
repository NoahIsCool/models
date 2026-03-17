"""
Hyperparameter sweep for hmm-train using Optuna TPE + ASHA (SuccessiveHalvingPruner).

Usage:
    python sweep.py \\
        --preprocessed-dir /path/to/shards \\
        [--val-dir /path/to/val] \\
        [--n-trials 100] \\
        [--study-name hmm-sweep] \\
        [--full-budget-steps 30000] \\
        [--log-every 250]
"""

import argparse
import queue
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import optuna

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RUNNER = Path(__file__).parent / "run.sh"
NUM_STATES = 256
NUM_WORKERS = 2
CHANNEL_CAPACITY = 8
POLL_INTERVAL_S = 5.0
# ASHA rungs: first rung fires at LOG_EVERY steps (set via CLI), then *3 each time
MAX_RUNG_STEPS = 5_000   # Rung 2 ceiling; binary is killed/completes by here
BATCH_SIZES = [32, 64]
SEQ_LENS = [64, 128, 256]

# Measured peak VRAM per training run (MiB)
VRAM_PER_RUN_MIB = 292


def gpu_slots_from_vram(gpu_id: int, vram_per_run_mib: float,
                        headroom_mib: float = 2048) -> int:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free",
             "--format=csv,noheader,nounits", f"--id={gpu_id}"],
            capture_output=True, text=True, check=True,
        )
        free_mib = int(result.stdout.strip())
        return max(1, int((free_mib - headroom_mib) // vram_per_run_mib))
    except Exception:
        # nvidia-smi not available or GPU not found — default to 1 slot
        return 1

# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------

def _read_last_metric(path: Path) -> dict | None:
    """Return the last valid JSON object from an NDJSON metrics file, or None."""
    try:
        lines = path.read_text().splitlines()
    except FileNotFoundError:
        return None
    import json
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return None

# ---------------------------------------------------------------------------
# Full-budget retraining
# ---------------------------------------------------------------------------

def _retrain_full(params: dict, save_path: Path, steps: int,
                  preprocessed_dir: Path, val_dir: Path | None,
                  log_every: int, gpu_id: int = 0) -> None:
    cmd = [
        str(RUNNER),
        "--preprocessed-dir", str(preprocessed_dir),
        "--num-states", str(NUM_STATES),
        "--num-steps", str(steps),
        "--learning-rate", str(params["lr"]),
        "--emission-diversity-weight", str(params["div_weight"]),
        "--batch-size", str(params["batch_size"]),
        "--max-seq-len", str(params["max_seq_len"]),
        "--log-every", str(log_every),
        "--num-workers", str(NUM_WORKERS),
        "--channel-capacity", str(CHANNEL_CAPACITY),
        "--gpu", str(gpu_id),
        "--save", str(save_path),
    ]
    if val_dir:
        cmd += ["--val-dir", str(val_dir)]
    print(f"  retraining → {save_path}  params={params}  gpu={gpu_id}")
    subprocess.run(cmd, check=True)

# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------

def make_objective(gpu_queue: "queue.Queue[int]",
                   preprocessed_dir: Path,
                   val_dir: Path | None,
                   log_every: int):
    def objective(trial: optuna.Trial) -> float:
        lr          = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
        div_weight  = trial.suggest_float("div_weight", 1e-4, 0.02, log=True)
        batch_size  = trial.suggest_categorical("batch_size", BATCH_SIZES)
        max_seq_len = trial.suggest_categorical("max_seq_len", SEQ_LENS)

        gpu_id = gpu_queue.get()
        metrics_path = Path(tempfile.mktemp(suffix=".jsonl"))
        try:
            cmd = [
                str(RUNNER),
                "--preprocessed-dir", str(preprocessed_dir),
                "--num-states", str(NUM_STATES),
                "--num-steps", str(MAX_RUNG_STEPS),
                "--learning-rate", str(lr),
                "--emission-diversity-weight", str(div_weight),
                "--batch-size", str(batch_size),
                "--max-seq-len", str(max_seq_len),
                "--log-every", str(log_every),
                "--metrics-file", str(metrics_path),
                "--num-workers", str(NUM_WORKERS),
                "--channel-capacity", str(CHANNEL_CAPACITY),
                "--gpu", str(gpu_id),
            ]
            if val_dir:
                cmd += ["--val-dir", str(val_dir)]

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            while proc.poll() is None:
                time.sleep(POLL_INTERVAL_S)
                last = _read_last_metric(metrics_path)
                if last:
                    metric = last.get("val_nll_per_tok") or last["train_nll_per_tok"]
                    trial.report(metric, last["step"])
                    if trial.should_prune():
                        proc.terminate()
                        proc.wait()
                        raise optuna.TrialPruned()

            last = _read_last_metric(metrics_path)
            return (
                (last.get("val_nll_per_tok") or last["train_nll_per_tok"])
                if last else float("inf")
            )
        finally:
            gpu_queue.put(gpu_id)
            metrics_path.unlink(missing_ok=True)

    return objective

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="HMM hyperparameter sweep (TPE + ASHA)")
    parser.add_argument("--preprocessed-dir", type=Path, required=True,
                        help="Directory of preprocessed token shards")
    parser.add_argument("--val-dir", type=Path, default=None,
                        help="Optional validation shard directory")
    parser.add_argument("--n-trials", type=int, default=100,
                        help="Total number of Optuna trials")
    parser.add_argument("--study-name", default="hmm-sweep",
                        help="Optuna study name (also used as SQLite DB filename)")
    parser.add_argument("--full-budget-steps", type=int, default=30_000,
                        help="Steps used when retraining top-3 configs at full budget")
    parser.add_argument("--log-every", type=int, default=250,
                        help="Rust binary --log-every; sets the first ASHA rung")
    args = parser.parse_args()

    if not RUNNER.exists():
        raise FileNotFoundError(
            f"Runner not found at {RUNNER}."
        )

    # Build GPU queue
    gpu_queue: "queue.Queue[int]" = queue.Queue()
    for gpu_id in [0, 1, 2]:
        slots = gpu_slots_from_vram(gpu_id, VRAM_PER_RUN_MIB)
        print(f"  GPU {gpu_id}: {slots} concurrent slot(s)  ({VRAM_PER_RUN_MIB} MiB/run)")
        for _ in range(slots):
            gpu_queue.put(gpu_id)
    n_workers = gpu_queue.qsize()
    print(f"Total concurrent trials: {n_workers}\n")

    # Create (or resume) Optuna study
    study = optuna.create_study(
        study_name=args.study_name,
        storage=f"sqlite:///{args.study_name}.db",
        direction="minimize",
        sampler=optuna.samplers.TPESampler(n_startup_trials=20, seed=42),
        pruner=optuna.pruners.SuccessiveHalvingPruner(
            min_resource=args.log_every,   # first rung fires at first logged step
            reduction_factor=3,
            bootstrap_count=5,
        ),
        load_if_exists=True,
    )

    objective = make_objective(
        gpu_queue,
        preprocessed_dir=args.preprocessed_dir,
        val_dir=args.val_dir,
        log_every=args.log_every,
    )

    study.optimize(
        objective,
        n_trials=args.n_trials,
        n_jobs=n_workers,
        show_progress_bar=True,
    )

    # Print summary
    print("\n=== Sweep complete ===")
    print(f"Best value : {study.best_value:.6f}")
    print(f"Best params: {study.best_params}")

    # Retrain top-3 surviving (completed) configs at full budget
    completed = [t for t in study.trials if t.value is not None]
    top3 = sorted(completed, key=lambda t: t.value)[:3]
    if not top3:
        print("No completed trials — skipping full-budget retraining.")
        return

    print(f"\nRetraining top-{len(top3)} configs for {args.full_budget_steps} steps each …")
    for rank, t in enumerate(top3, 1):
        save_path = Path(f"{args.study_name}_rank{rank}.safetensors")
        _retrain_full(
            t.params, save_path,
            steps=args.full_budget_steps,
            preprocessed_dir=args.preprocessed_dir,
            val_dir=args.val_dir,
            log_every=args.log_every,
        )
        print(f"  rank {rank} saved → {save_path}")


if __name__ == "__main__":
    main()
