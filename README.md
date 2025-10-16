# Image Similarity with Hierarchical‑Based Sampling (HBS)

> Clean, reproducible code for my thesis on hierarchy‑aware sampling and metric learning.  
> This README aligns names/sections with the thesis and clarifies data download & miners.

---

## Abbreviations & Notation (paper‑aligned)

- **HBS** — *Hierarchical‑Based Sampling* (taxonomy‑aware triplet formation).  
- **SCHEM** — *Stochastic Class‑based Hard Example Mining* (a dataset‑level hard‑negative miner; called `scbhem` in my older TF code).  
- **FE / CS / PS** — *Feature Extractor*, *Class Signature (classifier)*, *Parent Signature* heads.  
- **q / p / n** — *query*, *positive*, *negative* samples.  
- **L0/L1/L2/L3** — HBS levels controlling eligibility:
  - **L0**: pos = same class; neg = any other class  
  - **L1**: pos = same class; neg = different class **within the same L1 parent**  
  - **L2**: pos = same **L1 parent**; neg = different L1 but **same L2** (same species)  
  - **L3**: pos = same **L2** (species); neg = different **L2** (cross‑species)  
- **α, β, η** — SCHEM miner hyperparameters (nearest classes, pool oversampling factor, negatives scale).

---

## Thesis Alignment Map

- **Architecture (FE / CS / PS)** — §3.2–§3.5  
  ↳ `src/models/feature_extractor.py`, `src/models/fe_cs.py`, `src/models/fe_cs_ps.py`  
- **Triplet objective (Lt)** — §3.1, Eq. (11–14)  
  ↳ `triplet_loss_all_enumerations` in `src/models/losses.py` (enumerates Q×P×N).  
- **Auxiliary losses (Lc, Lp)** — §3.3 / §3.5; total loss: `Lt + Lc [+ Lp]`.  
- **Hierarchy levels (HBS)** — §3.4 (Figs. 9–12)  
  ↳ `make_pos_neg_masks` in `src/datasets/imagenet_hbs_dataset.py`.  
- **Batch construction & SCHEM miner** — §3.6 (Algorithm‑style)  
  ↳ `src/miners.py` and the `--mining old-hard` branch in `src/train.py` (q/p/n naming).

Inline comments in the code cite these sections so paper ↔ code stays explicit.

---

## What’s in this project

- Minimal, dependency‑light training + quick eval.
- **Mining strategies** (choose with `--mining`):
  - `all` — **Batch‑All** triplet (all valid in‑batch triplets).  
  - `hard` — **In‑batch Hard** (hardest negative per anchor).  
  - `semi-hard` — **In‑batch Semi‑Hard** (FaceNet window: `d_an ∈ (d_ap, d_ap + margin)`).  
  - `old-hard` — **Dataset‑level SCHEM** (thesis‑aligned, mirrors old TF code):  
    1) Embed q;  
    2) Use **CS** weights (Class Signatures) to pick nearest classes **P_c**;  
    3) Gather all images from **P_c** as candidates;  
    4) Embed candidates once;  
    5) Rank by max similarity to q;  
    6) Select negatives according to `--eta-take` policy (see below).

**SCHEM selection policy (now “correct” by default):**  
Top pool size = **β · (α − 1) · η**, take = **(α − 1) · η** (`--eta-take scaled`).  
For legacy parity with the very old TF snippet you can use `--eta-take half` (⌊η/2⌋).

**CLI hyperparameters:** `--alpha --beta --eta --eta-take {scaled,eta,half}`.

---

## Data & Hierarchy

Expected layout (see `data/data_layout.txt`):
```
data/imagenet_catdog_hf/train/<classname>/*.jpg
data/imagenet_catdog_hf/validation/<classname>/*.jpg
```
Hierarchy file: `data/catdog_hierarchy.json` maps **class → {L1, L2, synset}**.  
`HBSDataset` attaches `(class, L1, L2)` indices and maintains `class_to_indices` for SCHEM pools.

If no real images are found, the dataset **falls back to synthetic tensors** so smoke tests always run.

---

## Download: ImageNet‑1k Cats/Dogs Subset (Hugging Face)

This repo includes a slim downloader: `src/datasets//download_catdog_from_hf.py`.

**Prereqs (one‑time):**
```bash
pip install -U datasets "huggingface_hub[cli]" pyarrow tqdm
huggingface-cli login  # paste your HF token
huggingface-cli whoami # sanity check
```
Then, on the Hugging Face page for **imagenet‑1k**, click to **accept the terms** so your account can access the files.

**Run examples:**
```bash
# Train only (default quotas 100/train, 50/val)
python src/datasets/download_catdog_from_hf.py --out data/imagenet_catdog_hf

# Include official validation split and bump quotas
python src/datasets/download_catdog_from_hf.py --use-official-val   --train-per-class 200 --val-per-class 100

# Resume from previous run and start later in the shard list
python src/datasets/download_catdog_from_hf.py --start-index-train 10 --resume
```

**Notes:**
- The script writes raw JPEG bytes per class WNID under the output root and records progress in `SHARD_STATE.json` (auto‑resume).  
- It uses PyArrow to stream Parquet shards quickly and tries multiple schema shapes (`bytes,label` → `image.bytes,label` → `image,label`).  
- Set `HF_TOKEN` in the environment or rely on your persisted CLI login.  
- Ensure a few GB of free disk space; you can raise/lower per‑class quotas with flags.

**Makefile convenience (optional):**
```make
data-catdog:
	. $(VENV)/bin/activate && $(PY) src/datasets/download_catdog_from_hf.py --out data/imagenet_catdog_hf
```

---

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip && pip install -r requirements.txt
```

Sanity run (no data needed):
```bash
python quick_smoke2.py
# writes: results/metrics.json & results/tsne.png
```

Train (choose miner + HBS level):
```bash
# Batch‑all (default loop)
python -m src.train --arch fe_cs_ps --sampling L3 --epochs 5 --mining all

# In‑batch hard
python -m src.train --arch fe_cs_ps --sampling L3 --epochs 5 --mining hard

# In‑batch semi‑hard
python -m src.train --arch fe_cs_ps --sampling L3 --epochs 5 --mining semi-hard

# Dataset‑level SCHEM (thesis‑aligned, default “scaled” selection)
python -m src.train --arch fe_cs_ps --sampling L3 --epochs 5 --mining old-hard   --alpha 4 --beta 4 --eta 8 --eta-take scaled
```

Make targets (optional):
```bash
make train          # mining=all
make train-hard     # mining=hard
make train-semi     # mining=semi-hard
make train-old-hard # mining=old-hard (uses your CLI flags if you add them)
```

---

## Losses (paper mapping)

- **Lt (Triplet)** — Eq. (11–14): `triplet_loss_all_enumerations(q,p,n)`  
- **Lc (Class CE)** — on CS logits when FE‑CS(‑PS) is active  
- **Lp (Parent CE)** — on PS logits when FE‑CS‑PS is active  
- **Total**: `L = Lt + Lc [+ Lp]`

We avoid feature L2‑norm during training unless explicitly needed; miners apply normalization when required (per thesis discussion).

---

## Reproducibility Tips

- Fix seeds (torch / numpy) if you need strict comparability.  
- Log **counts of q/p/n and mined negatives** per epoch (easy to add in `train.py`).  
- For legacy TF parity, set `--eta-take half` (⌊η/2⌋); otherwise the default `scaled` is recommended.

---

## Citation

If you use this code or ideas, please cite:

> John Rothman, *Sampling Techniques for Image Similarity*, 2020.

---

## Changelog (paper‑alignment)

- Added **SCHEM (old‑hard)** dataset‑level miner and q/p/n‑style training branch.  
- Added **all‑enumerations (Eq. 11–14)** triplet loss.  
- Documented **L0–L3**, clarified **FE/CS/PS** heads and `Lt+Lc+Lp`.  
- **Updated SCHEM selection:** default is **(α−1)·η** from the top **β·(α−1)·η** (use `--eta-take half` for legacy).  
- New **HF downloader** section + Makefile/data hints.
