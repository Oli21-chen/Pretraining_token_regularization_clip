# CLIP Token Regularization

Fine-tune [CLIP](https://arxiv.org/abs/2103.00020) (ViT-B/16) on the Flickr8k image–caption dataset and compare a **baseline** contrastive model against a **regularized** variant that applies entropy-based token modulation during encoding.

## What this repo contains

| File | Purpose |
|------|---------|
| `train.py` | Core library: dataset loading, models, training loop, evaluation, plotting |
| `train_baseline.py` | Train the baseline CLIP fine-tuning run |
| `train_regularized.py` | Train the entropy-regularized CLIP model |
| `compare_results.py` | Load saved checkpoints and evaluate on the test split |
| `clip-model/` | Local Hugging Face CLIP config + tokenizer (weights downloaded separately) |

## Method

Both models share the same contrastive training objective (symmetric image↔text cross-entropy with temperature scaling). The regularized model adds an `EntropyLayer` that:

1. Computes per-token entropy from encoder hidden states (base-2 log).
2. Layer-normalizes the entropy and adds it back to the features as a residual.
3. Adds a regularization term `mean(|entropy|)` to the total loss.

You can pool features either from CLIP’s CLS-like outputs (`use_*_cls=True`) or from mean-pooled patch/token embeddings (`use_*_cls=False`). Projection heads map features to 512-dim L2-normalized embeddings for retrieval.

Evaluation uses image-to-text and text-to-image **Recall@1 / @5 / @10** on a held-out test split (80/10/10 train/val/test, seed 42).

## What to put on GitHub

GitHub is best for **source code and small config files**, not large binaries. Recommended layout:

### Include (commit these)

- All Python scripts (`train.py`, `train_*.py`, `compare_results.py`)
- `README.md`, `requirements.txt`, `.gitignore`
- Small CLIP assets in `clip-model/`:
  - `config.json`, `preprocessor_config.json`
  - `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`, `special_tokens_map.json`

### Exclude (listed in `.gitignore`)

| Path | Reason |
|------|--------|
| `clip-model/pytorch_model.bin` (~571 MB) | Exceeds GitHub’s 100 MB file limit |
| `clip-model/flax_model.msgpack` (~571 MB) | Same |
| `clip-model/.cache/` | Hugging Face download cache |
| `data/` | Flickr8k is large and not freely redistributable in most setups |
| `models/` | Trained checkpoints (~28 MB each); regenerate or use [Git LFS](https://git-lfs.com/) |
| `runs/`, `outputs/` | TensorBoard logs and result JSON/plots — regenerate locally |

> **Tip:** Document how to download the base model (below) instead of committing weights. If you need to share trained checkpoints, use Git LFS or a release asset on GitHub / Hugging Face Hub.

## Setup

### 1. Clone and install dependencies

```bash
git clone <your-repo-url>
cd clip_token_reg
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download the CLIP base model

The repo expects a local `clip-model/` directory. Download OpenAI’s ViT-B/16 checkpoint from Hugging Face (tokenizer/config files may already be present):

```bash
pip install huggingface_hub
huggingface-cli download openai/clip-vit-base-patch16 \
  --local-dir clip-model \
  --local-dir-use-symlinks False
```

Or in Python:

```python
from transformers import CLIPModel, CLIPProcessor
CLIPModel.from_pretrained("openai/clip-vit-base-patch16").save_pretrained("clip-model")
CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16").save_pretrained("clip-model")
```

### 3. Prepare Flickr8k

Place the dataset so it can be found at `data/Flickr8k/` (or update `DATA_DIR` in `train.py`):

```
data/Flickr8k/
  Flicker8k_Dataset/    # or Flickr8k_Dataset/
    *.jpg
  Flickr8k.token.txt
```

Obtain Flickr8k from the [official source](https://www.kaggle.com/datasets/adityajn105/flickr8k) or your institution’s copy.

### 4. Configure paths

Edit the top of `train.py` if your layout differs:

```python
DATA_DIR = "/path/to/data/Flickr8k"
MODEL_PATH = "/path/to/clip-model"   # or use str(BASE_DIR / "clip-model")
```

`ensure_paths()` will try common fallbacks (e.g. `Flikr8k` → `Flickr8k`, `BASE_DIR / "data"`).

## Usage

Train each variant separately (recommended):

```bash
python train_baseline.py
python train_regularized.py
```

Compare checkpoints on the test set:

```bash
python compare_results.py
```

Checkpoints are written to `models/` (`best_baseline.pth`, `best_regularized.pth`, plus `last_*.pth` for resume). TensorBoard logs go to `runs/`:

```bash
tensorboard --logdir=runs
```

Training histories are saved to `outputs/baseline_history.json` and `outputs/regularized_history.json`.

### Default hyperparameters

- Optimizer: AdamW, lr `1e-4`, weight decay `0.01`
- Scheduler: 10% linear warmup + cosine decay (per step)
- Epochs: 100
- Batch size: 256 (`train_baseline.py` / `train_regularized.py`)
- Gradient clipping: max norm 1.0

### Pooling flags

`train_baseline.py` and `train_regularized.py` set `USE_IMAGE_CLS` / `USE_TEXT_CLS` independently. **Use the same flags when loading checkpoints in `compare_results.py`**, and point `compare_results.py` at the checkpoint filenames you actually saved.

## Project structure (after setup)

```
clip_token_reg/
├── train.py
├── train_baseline.py
├── train_regularized.py
├── compare_results.py
├── requirements.txt
├── README.md
├── .gitignore
├── clip-model/          # config + tokenizer + pytorch_model.bin (local only)
├── data/Flickr8k/       # not in git
├── models/              # not in git (trained weights)
├── runs/                # not in git (TensorBoard)
└── outputs/             # not in git (metrics JSON, plots)
```

## License

CLIP weights and Flickr8k are subject to their respective licenses. Add a license file for your code if you plan to open-source it.
