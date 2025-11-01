# Image Similarity with Hierarchical‑Based Sampling (HBS)

> Clean, reproducible code for my master’s thesis on **hierarchy‑aware sampling** and metric learning.  
> Names, flags, and sections mirror the thesis so you can jump between paper ↔ code without guessing.

---

## TL;DR
This repo implements **Hierarchical‑Based Sampling (HBS)** for triplet learning and a tiny **FE‑CS‑PS** head (Feature Extractor → Class Signatures → Parent Signatures).  
Instead of only tuning the loss or miners, HBS reformulates **how triplets are sampled** using the dataset’s **class hierarchy** (L0–L3). The outcome is a feature space with **better global structure**—nearest neighbors stay meaningful beyond small local clusters.

---

## Overview (why HBS)
**Problem.** Classic metric learning often nails the top‑1 neighbor but fails to separate broad groups (e.g., cats vs. dogs co‑mingled).  
**Idea.** Use the taxonomy to pick smarter query/positive/negative sets across hierarchy levels during training.  
**Result.** A globally organized embedding that still preserves fine‑grained class detail.

### Abbreviations & Notation
- **HBS** — *Hierarchical‑Based Sampling* (taxonomy‑aware triplet formation)  
- **SCHEM** — *Stochastic Class‑based Hard Example Mining* (dataset‑level hard miner; called `scbhem` in very old TF code)  
- **FE / CS / PS** — *Feature Extractor*, *Class Signature (classifier)*, *Parent Signature* heads  
- **q / p / n** — *query*, *positive*, *negative* samples  
- **L0/L1/L2/L3** — HBS levels controlling eligibility:  
  - **L0**: pos = same class; neg = any other class  
  - **L1**: pos = same class; neg = different class **within the same L1 parent**  
  - **L2**: pos = same **L1 parent**; neg = different L1 but **same L2**  
  - **L3**: pos = same **L2**;  neg = different **L2** (cross‑group)
- **α, β, η** — SCHEM hyperparams (nearest classes, pool oversampling factor, negatives scale)

---

## Thesis ↔ Code Map
- **Architecture (FE / CS / PS)** — §3.2–§3.5  
  ↳ `src/models/feature_extractor.py`, `src/models/fe_cs.py`, `src/models/fe_cs_ps.py`  
- **Triplet objective (Lt)** — §3.1, Eq. 11–14  
  ↳ `triplet_loss_all_enumerations` in `src/models/losses.py`  
- **Auxiliary losses (Lc, Lp)** — §3.3 / §3.5; total: `L = Lt + Lc [+ Lp]`  
- **Hierarchy levels (HBS)** — §3.4 (figures)  
  ↳ `make_pos_neg_masks` in `src/datasets/imagenet_hbs_dataset.py`  
- **Batch construction & SCHEM miner** — §3.6  
  ↳ `src/miners.py` and `--mining old-hard` branch in `src/train.py` (q/p/n naming)

Inline comments in the code reference these sections so paper ↔ code stays explicit.

---

## What’s in this repo
- **Minimal training loop** with neat hooks for miners & heads  
- **Mining strategies** (select via `--mining`):  
  - `all` — Batch‑All triplets (enumerates all valid in‑batch triplets)  
  - `hard` — In‑batch Hard (hardest negative per anchor)  
  - `semi-hard` — In‑batch Semi‑Hard (`d_an ∈ (d_ap, d_ap + margin)`)  
  - `old-hard` — Dataset‑level **SCHEM** (thesis‑aligned; mirrors older TF code)
- **SCHEM selection policy** (default is “correct”):  
  Top pool size = **β · (α − 1) · η**; take = **(α − 1) · η** ⇒ `--eta-take scaled`  
  For legacy parity with a very old TF snippet: `--eta-take half` (⌊η/2⌋)
- **Quick smoke test** that runs without any dataset and writes `results/metrics.json` & `results/tsne.png`

---

## Install
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip && pip install -r requirements.txt
```

---

## Data & Hierarchy
Expected layout (see `data/data_layout.txt`):
```
data/imagenet_catdog_hf/train/<classname>/*.jpg
data/imagenet_catdog_hf/validation/<classname>/*.jpg
```
- Hierarchy file: `data/catdog_hierarchy.json` maps **class → {L1, L2, synset}**  
- `HBSDataset` attaches `(class, L1, L2)` indices and maintains `class_to_indices` for SCHEM pools  
- If no images are found, the dataset **falls back to synthetic tensors** so smoke tests always run

### Download: ImageNet‑1k Cats/Dogs subset (Hugging Face)
```bash
pip install -U datasets "huggingface_hub[cli]" pyarrow tqdm
huggingface-cli login  # paste your HF token
huggingface-cli whoami # sanity check

# Train only (default quotas 100/train, 50/val):
python src/datasets/download_catdog_from_hf.py --out data/imagenet_catdog_hf

# Include official validation split and bump quotas:
python src/datasets/download_catdog_from_hf.py --use-official-val --train-per-class 200 --val-per-class 100

# Resume later in the shard list:
python src/datasets/download_catdog_from_hf.py --start-index-train 10 --resume
```
**Notes.** The script writes raw JPEG bytes per WNID and tracks progress in `SHARD_STATE.json` (auto‑resume). Set `HF_TOKEN` in env or rely on your CLI login.

---

## Quickstart (works without data)
```bash
python quick_smoke2.py
# -> results/metrics.json and results/tsne.png
```

---

## Training recipes
Pick a miner (`--mining`) and an HBS level (`--sampling L{0,1,2,3}`). The **FE‑CS‑PS** head is a solid default.
```bash
# Batch‑all (default loop)
python -m src.train --arch fe_cs_ps --sampling L3 --epochs 5 --mining all

# In‑batch hard / semi‑hard
python -m src.train --arch fe_cs_ps --sampling L3 --epochs 5 --mining hard
python -m src.train --arch fe_cs_ps --sampling L3 --epochs 5 --mining semi-hard

# Dataset‑level SCHEM (old‑hard) with selection policy
python -m src.train --arch fe_cs_ps --sampling L3 --epochs 5 --mining old-hard   --alpha 4 --beta 4 --eta 8 --eta-take scaled
```
Optional Make targets:
```make
make train          # mining=all
make train-hard     # mining=hard
make train-semi     # mining=semi-hard
make train-old-hard # mining=old-hard (reads your CLI flags)
```

---

## Evaluation & visualization
During smoke or training runs, the repo writes:
- **`results/metrics.json`** — includes R@K and **A@K** (accuracy among top‑K neighbors) at multiple hierarchy levels (L0/L1/L2)  
- **`results/tsne.png`** — quick 2‑D view of the embedding

Why both **R@K** *and* **A@K**? R@K captures “was the right class present in top‑K,” while A@K shows how **globally organized** the top‑K is—useful to catch cases where local hits are fine but cats & dogs still mix.

---

## Losses (paper mapping)
- **Lt (Triplet)** — Eq. 11–14: `triplet_loss_all_enumerations(q,p,n)`  
- **Lc (Class CE)** — on CS logits when FE‑CS(‑PS) is active  
- **Lp (Parent CE)** — on PS logits when FE‑CS‑PS is active  
- **Total**: `L = Lt + Lc [+ Lp]`

We typically avoid feature L2‑norm *during training* unless explicitly needed; miners apply normalization as required.

---

## Configuration flags (common)
| Flag | Meaning | Typical values |
|---|---|---|
| `--arch` | Model head | `fe`, `fe_cs`, `fe_cs_ps` |
| `--sampling` | HBS level | `L0`, `L1`, `L2`, `L3` |
| `--mining` | Miner | `all`, `hard`, `semi-hard`, `old-hard` |
| `--alpha --beta --eta` | SCHEM hyperparams | integers (e.g., 4, 4, 8) |
| `--eta-take` | SCHEM selection policy | `scaled`, `eta`, `half` |
| `--epochs` | Training epochs | 1–100 |
| `--bs` / `--lr` / `--margin` | Usual suspects | task‑dependent |

---

## Reproducibility & tips
- Fix seeds (PyTorch & NumPy) for strict comparability  
- Log counts of **q/p/n** and mined negatives per epoch (easy to add in `train.py`)  
- For legacy TF parity, set `--eta-take half`; otherwise prefer the default **scaled** policy

---

## Troubleshooting
- **“No images found, but script runs anyway”** → You hit the synthetic‑tensor fallback. Check your `data/…` layout and class names.  
- **“HF download errors”** → Ensure you’ve accepted the dataset terms and `huggingface-cli whoami` succeeds; set `HF_TOKEN` if running headless.  
- **“All neighbors same class, poor global structure”** → Try **L3** sampling and enable **FE‑CS‑PS** to add hierarchy‑aware supervision.  
- **“SCHEM is slow”** → Lower `η`, or stick to in‑batch miners for quick iterations.

---

## Citation
If you use this code or ideas, please cite:

> Rothman, J. *Sampling Techniques for Image Similarity*. Master’s Thesis, Stiftung Universität Hildesheim, 2020.
