# hmm — Hidden Markov Model trained on C4

A from-scratch HMM (gradient-based Baum-Welch via Adam) trained on token IDs
from the C4 corpus.  The full pipeline is:

```
C4 .json.gz shards  →  preprocess  →  token-ID binary shards  →  hmm-train  →  model.safetensors
```

---

## Prerequisites

| Tool | Version | Notes |
|------|---------|-------|
| Rust + Cargo | stable ≥ 1.85 | `rustup update stable` |
| C/C++ build tools | any recent | needed to compile `libtorch` bindings |
| Internet access | — | `tch` downloads LibTorch on first build; `preprocess` downloads the GPT-2 tokenizer from HuggingFace on first run |

> **LibTorch is downloaded automatically** by the `tch` crate the first time
> you build.  Expect a ~500 MB download.  It is cached in
> `~/.cache/torch/libtorch/`.

---

## 1  Get the C4 data

C4 is hosted on HuggingFace as [`allenai/c4`](https://huggingface.co/datasets/allenai/c4).
The English no-blocklist split ships as 1 024 gzip-compressed JSON shards.

### Option A — `huggingface-cli` (recommended)

```bash
pip install huggingface_hub

# Download a handful of shards for a quick test
huggingface-cli download allenai/c4 \
    --repo-type dataset \
    --include "en.noblocklist/c4-train.0000*" \
    --local-dir data/c4/en.noblocklist

# Download all 1 024 shards (≈ 300 GB compressed)
huggingface-cli download allenai/c4 \
    --repo-type dataset \
    --include "en.noblocklist/*.json.gz" \
    --local-dir data/c4/en.noblocklist
```

### Option B — Python `datasets` library

```python
from datasets import load_dataset
ds = load_dataset("allenai/c4", "en.noblocklist", split="train", streaming=False)
# shards land in ~/.cache/huggingface/datasets/allenai___c4/
```

After either option your shards should look like:

```
data/c4/en.noblocklist/
  c4-train.00000-of-01024.json.gz
  c4-train.00001-of-01024.json.gz
  ...
```

---

## 2  Build

```bash
cargo build --release
```

Both binaries are produced:

| Binary | Path |
|--------|------|
| `hmm-train` (main) | `target/release/hmm` |
| `preprocess` | `target/release/preprocess` |

---

## 3  Preprocess shards

The `preprocess` binary tokenizes every `.json.gz` shard and writes a
length-prefixed binary format that the DataLoader can `mmap` directly.

```bash
cargo run --release --bin preprocess -- \
    --input-dir  data/c4/en.noblocklist \
    --output-dir data/c4/preprocessed \
    --tokenizer  gpt2 \
    --jobs       8
```

### Key flags

| Flag | Default | Description |
|------|---------|-------------|
| `--input-dir` | *(required)* | Directory containing `*.json.gz` C4 shards |
| `--output-dir` | *(required)* | Destination for `*.bin` / `*.idx` / `*.meta` files |
| `--tokenizer` | `gpt2` | HuggingFace model ID **or** path to a local `tokenizer.json` |
| `--jobs` | `8` | Rayon parallel workers |
| `--shards N` | *(all)* | Process only the first N shards (handy for smoke tests) |

### Tokenizer resolution

- If `--tokenizer` is an **existing file path** it is loaded directly from disk.
- Otherwise it is treated as a **HuggingFace model identifier** and downloaded
  via the Hub API (`gpt2`, `meta-llama/Llama-3.2-1B`, etc.).

### Output layout

Each input shard produces three sibling files:

```
data/c4/preprocessed/
  shard_00000.bin   # [u32 token_count][i64 token_id × token_count] per sequence
  shard_00000.idx   # u64 byte offset per sequence
  shard_00000.meta  # {"mode":"tokens","vocab_size":50257,"num_seqs":N}
  shard_00001.bin
  ...
```

---

## 4  Train

```bash
cargo run --release -- \
    --preprocessed-dir data/c4/preprocessed \
    --num-states   8     \
    --num-steps    1000  \
    --batch-size   16    \
    --max-seq-len  128   \
    --learning-rate 1e-3 \
    --log-every    10    \
    --save         models/hmm.safetensors
```

### Key flags

| Flag | Default | Description |
|------|---------|-------------|
| `--preprocessed-dir` | *(required)* | Directory produced by `preprocess` |
| `--num-states` | `8` | Hidden states in the HMM |
| `--num-steps` | `1000` | Total gradient steps |
| `--batch-size` | `16` | Sequences per gradient step |
| `--max-seq-len` | `128` | Truncate / zero-pad sequences to this length |
| `--learning-rate` | `1e-3` | Adam learning rate |
| `--log-every` | `10` | Emit a JSON log line every N steps |
| `--save` | *(none)* | Save weights after training (`.safetensors`) |

### Memory

The emission matrix is `[num_states × vocab_size]`.  With GPT-2 (`vocab_size=50257`)
and `num_states=8` that is ~1.6 MB.  The forward algorithm runs in O(N² × T) per
sequence, so keep `num_states` modest (≤ 32) for CPU training.

---

## 5  Parsed output

Training progress is emitted to **stdout** as newline-delimited JSON; all other
messages go to **stderr**.

```
{"step":0,"nll":86432.1200,"nll_per_seq":5402.0075,"seqs":16,"tokens":2048}
{"step":10,"nll":84198.5612,"nll_per_seq":5262.4101,"seqs":16,"tokens":2048}
{"step":20,"nll":82011.3344,"nll_per_seq":5125.7084,"seqs":16,"tokens":2048}
...
```

| Field | Type | Description |
|-------|------|-------------|
| `step` | int | Gradient step index (0-based) |
| `nll` | float | Total negative log-likelihood for the batch |
| `nll_per_seq` | float | `nll / batch_size` — main loss metric to watch |
| `seqs` | int | Number of sequences in this batch |
| `tokens` | int | `seqs × max_seq_len` |

### Redirect & parse

```bash
# Save log separately from stderr
cargo run --release -- \
    --preprocessed-dir data/c4/preprocessed \
    --num-steps 500 \
    2>train.log | tee results.jsonl

# Extract nll_per_seq with jq
jq '.nll_per_seq' results.jsonl

# Quick plot with Python
python3 - <<'EOF'
import json, sys
rows = [json.loads(l) for l in open("results.jsonl")]
steps = [r["step"] for r in rows]
loss  = [r["nll_per_seq"] for r in rows]
for s, l in zip(steps, loss):
    print(f"step {s:>5}  nll/seq {l:.2f}")
EOF
```

---

## 6  Quick end-to-end smoke test

Uses only two shards and 50 steps so it finishes in under a minute:

```bash
# 1. preprocess 2 shards
cargo run --release --bin preprocess -- \
    --input-dir  data/c4/en.noblocklist \
    --output-dir /tmp/hmm_smoke \
    --shards 2

# 2. train for 50 steps
cargo run --release -- \
    --preprocessed-dir /tmp/hmm_smoke \
    --num-states 4 \
    --num-steps  50 \
    --log-every  5
```

Expected output (values will differ):

```
{"step":0,"nll":43210.1234,"nll_per_seq":2700.6327,"seqs":16,"tokens":2048}
{"step":5,"nll":42100.5511,"nll_per_seq":2631.2844,"seqs":16,"tokens":2048}
...
```

---

## 7  Run the test suite

```bash
cargo test              # all tests
cargo test data::       # DataLoader unit tests only
cargo test hmm::        # HMM unit tests only
```

---

## Project layout

```
src/
  main.rs          # CLI training loop (C4DataLoader → HMM)
  hmm.rs           # HiddenMarkovModel: forward, Viterbi, fit, sample, save/load
  data.rs          # C4DataLoader: background workers, mmap shard reader
  utils.rs

src/bin/
  preprocess.rs    # Tokenize C4 shards → binary format

data/c4/
  en.noblocklist/  # raw .json.gz shards (downloaded separately)
  preprocessed/    # output of preprocess binary

models/            # saved .safetensors checkpoints
```
