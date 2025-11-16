# Image Similarity with Hierarchical-Based Sampling (HBS)

> Clean, reproducible code for a thesis on hierarchy-aware sampling and metric learning.  
> Includes FE / CS / PS heads, multiple miners (Batch-All, in-batch Hard / Semi-Hard, and dataset-level SCHEM), and an ImageNet cats/dogs downloader for quick starts.

---

## Table of Contents

- [Overview](#overview)
- [Concepts at a Glance](#concepts-at-a-glance)
- [Problem & Solution](#problem--solution)
- [Understanding the Hierarchy](#understanding-the-hierarchy)
- [Hierarchical-Based Sampling Explained](#hierarchical-based-sampling-explained)
- [Architecture Components](#architecture-components)
- [Feature Space Visualization](#feature-space-visualization)
- [Evaluation Metrics](#evaluation-metrics)
- [Computational Efficiency](#computational-efficiency)
- [Ablation Studies](#ablation-studies)
- [Repository Layout](#repository-layout)
- [Installation](#installation)
- [Dataset Setup](#dataset-setup)
- [Quick Start](#quick-start)
- [Training Options](#training-options)
- [Research Questions Answered](#research-questions-answered)
- [Troubleshooting](#troubleshooting)
- [Citation](#citation)
- [Future Work](#future-work)
- [License](#license)

---

## Overview

This repository implements **Hierarchical-Based Sampling (HBS)** for deep metric learning on an ImageNet cat/dog subset. The goal is to exploit the label hierarchy (cats vs. dogs, breed groups, individual classes) during triplet construction to learn a **globally structured embedding** rather than only tight per-class clusters.

**Highlights**

- Hierarchy-aware triplet sampling (L0–L3)
- FE / CS / PS architectures with auxiliary heads
- Multiple mining strategies (Batch-All, in-batch hard/semi-hard, SCHEM)
- Reproducible evaluation: R@K and A@K across hierarchy levels
- Ready-to-use ImageNet cat/dog subset downloader (HuggingFace)

---

## Concepts at a Glance

**Abbreviations**

- **HBS** — Hierarchical-Based Sampling (taxonomy-aware triplet formation)
- **SCHEM** — Stochastic Class-based Hard Example Mining (dataset-level negative miner)
- **FE / CS / PS** — Feature Extractor, Class Signatures (class head), Parent Signatures (parent head)
- **q / p / n** — query, positive, negative samples
- **L0/L1/L2/L3** — HBS levels controlling triplet eligibility

**What HBS changes**  
HBS uses the ImageNet-style tree (Animal → Cat/Dog → L1 groups → leaf classes) to define which samples are eligible as positives/negatives. That lets us *train the structure we want* in the embedding space, not just in-class compactness.

---

## Problem & Solution

**Problem.** Classic metric learning often nails the top-1 neighbor but fails to separate broad groups (e.g., cats vs. dogs co-mingled).

**Idea.** Use the taxonomy to pick smarter query/positive/negative sets across hierarchy levels during training.

**Result.** A globally organized embedding that still preserves fine-grained class detail.

---

## Understanding the Hierarchy

### ImageNet CatDog Subset Structure

![Hierarchy Structure](images/hierarchy_tree.png)  
*Figure 8 from thesis (images/Fig8.png): Subset of ImageNet showing the Animal branch (Level 3) down to individual classes (Level 0).*

The CatDog dataset uses a 4-level hierarchy:

- **Level 3**: Animal (root)
- **Level 2**: Canine vs. Feline
- **Level 1**: Specific breed groups (Sheepdog, Toy Dog, Domestic Cat, Big Cat)
- **Level 0**: Individual classes (leaf nodes)

<sub>**Why it matters:** HBS assumes descendants under a node are more similar to each other than to descendants of a sibling node. Training with that assumption lets the model learn *global* structure (e.g., "all dogs together; all cats together") in addition to tight in-class clusters.</sub>

---

## Hierarchical-Based Sampling Explained

HBS creates different triplet relationships based on which hierarchy level you sample from. Each level enforces different positive/negative constraints:

**Legend:** Blue circle = **Q** (query class), Green circle = **P** (eligible positive classes), Red circle = **N** (eligible negative classes).

### Level 0 (L0) – Class-Based Sampling

![L0 Sampling](images/L0.png)  
*Figure 9 from thesis (images/Fig9.png): Traditional class-based sampling where query and positive must be the same class.*

**Constraints:**

- Query & Positive: Same class (y_q = y_p)
- Negative: Any different class (y_q ≠ y_n)

**Example triplets:** `[C1, C1, C2], [C1, C1, C3]`

<sub>**Takeaway:** Strong in-class compactness, but no incentive to organize different classes (or higher-level groups), so the global map can look "scrambled." Sensitive to label noise—some ImageNet cat classes contain mislabels, which can lead to overfitting and odd neighborhoods. Use as a baseline or when class purity is high.</sub>

---

### Level 1 (L1) – Restricted Negative Sampling

![L1 Sampling](images/L1.png)  
*Figure 10 from thesis (images/Fig10.png): L1 sampling restricts negatives to within the same Level 1 parent, removing easier cross-group comparisons.*

**Constraints:**

- Query & Positive: Same class
- Negative: Different class, but same Level 1 parent

**Example triplets:** `[C1, C1, D3], [C1, C1, C4], [C1, C1, D1]`

<sub>**Takeaway:** Removes many "easy" negatives and forces fine-grained boundaries *within* a parent group. Good when you want strong per-class separation among very similar siblings (e.g., nearby dog breeds) while remaining class-pure on the positive side.</sub>

---

### Level 2 (L2) – Fine-Grained Positive Sampling

![L2 Sampling](images/L2.png)  
*Figure 11 from thesis (images/Fig11.png): L2 enables fine-grained comparisons by allowing positives from sibling classes within the same Level 1 parent.*

**Constraints:**

- Query, Positive, Negative: All from same Level 2 node
- Query & Positive: Same Level 1 parent
- Query & Negative: Different Level 1 parents

**Example triplets:** `[C1, C2, C4], [C1, C3, C4], [C1, C1, C6]`

<sub>**Takeaway:** Encourages the embedding to cluster by **L1 parents**. You often see clearer group "blobs" (all small dogs together) but looser borders between individual classes than with L0/L1. Useful to teach the model that siblings under a parent should live near each other.</sub>

---

### Level 3 (L3) – Cross-Group Sampling

![L3 Sampling](images/L3.png)  
*Figure 12 from thesis (images/Fig12.png): L3 sampling creates cat vs. dog comparisons while maintaining fine-grained positive relationships.*

**Constraints:**

- Query, Positive, Negative: All from same Level 3 node
- Query & Positive: Same Level 2 parent (all cats or all dogs)
- Query & Negative: Different Level 2 parents (cats vs. dogs)

**Example triplets:** `[C1, C2, D4], [C1, C4, D1], [C1, C1, D4]`

<sub>**Takeaway:** Enforces a global **species-level** split (cats vs. dogs) with consistent structure across the map. Great for retrieval that benefits from "zooming out" in semantic space—nearest neighbors will be the right *kind* (cat vs dog) even when class IDs differ.</sub>

---

## Architecture Components

### Feature Extraction & Loss Components

The repo implements three architectures that build upon each other:

1. **FE (Feature Extractor)** – Baseline Siamese network  
   - Single triplet loss: `L = L_t`

2. **FE-CS (+ Class Signatures)** – Adds class prediction head  
   - Combined loss: `L = L_t + L_c`  
   - CS enables efficient hard negative mining via learned class representations

3. **FE-CS-PS (+ Parent Signatures)** – Adds hierarchy-aware parent prediction  
   - Full loss: `L = L_t + L_c + L_p`  
   - PS enforces hierarchical structure in the feature space

**Loss Components:**

- **L_t (Triplet Loss)** — Ensures query-positive pairs are closer than query-negative pairs (Eq. 11-14 in thesis)
- **L_c (Class Cross-Entropy)** — Auxiliary classification loss on CS head (§3.3)
- **L_p (Parent Cross-Entropy)** — Hierarchy-aware loss on PS head (§3.5)

The FE-CS-PS architecture consistently outperforms simpler variants across most metrics by enforcing both class-level and hierarchical structure simultaneously.

---

## Feature Space Visualization

### Impact of Different Sampling Methods

The following t-SNE visualizations show how different sampling strategies organize the feature space.

#### L0 Sampling – Class Clusters

![L0 TSNE](images/Fig20.png)  
*Figure 20 from thesis: L0 sampling with FE-CS-PS creates tight class clusters but lacks global structure. Cat and dog classes intermingle.*

**Characteristics:**

- Excellent class separation (high R@1)
- Poor global organization – neighboring classes may be very dissimilar
- Cat/dog groups are not clearly separated
- **Test R@1: 67.8%**

<sub>**Reading guide:** If **L0** training dominates, expect tight leaf-class islands but messy global layout. CS arrows show learned class signatures positioned near their respective class clusters.</sub>

---

#### L3 Sampling – Hierarchical Organization

![L3 TSNE](images/Fig22.png)  
*Figure 22 from thesis: L3 sampling with FE-CS-PS creates the most structured feature space with clear Level 2 separation.*

**Characteristics:**

- Clear cat/dog separation (Level 2)
- Well-defined Level 1 clusters within each Level 2 group
- Best global structure for image retrieval
- All large cats cluster together (bottom left), large dogs (bottom right), small dogs (top right), small cats (middle left)
- **Test R@1: 59.3%**

<sub>**Reading guide:** With **L2/L3** or **FE-CS-PS**, expect broader species/group continents and smoother transitions between sibling classes. Clear species separation indicates the model captured higher-level structure. Overlaps between Cat/Dog clusters often surface in images with similar poses or background bias; that's normal and informative.</sub>

---

## Evaluation Metrics

### Accuracy at K Neighbors (A@K)

Unlike Recall@K which only checks if *any* correct class appears in top-K, A@K measures the *proportion* of correct classifications among the top-K neighbors. This better captures feature space structure.

#### L0 Sampling Results

![L0 A@K](images/accuracy_l0.png)  
*Figure 24 from thesis: FE-CS-PS consistently outperforms baseline architectures across all hierarchy levels.*

**Key findings:**

- FE-CS-PS shows ~7% improvement at Level 2
- Benefits peak around 50 neighbors (one class size)
- Poor Level 1/2 accuracy indicates lack of global structure

#### L1 Sampling Results

![L1 A@K](images/accuracy_l1.png)  
*Figure 25 from thesis: Restricted negative sampling shows more modest improvements.*

**Key findings:**

- Similar architecture trends but smaller gains
- Peak improvements around 50 neighbors
- Demonstrates importance of negative class diversity

#### L2 Sampling Results

![L2 A@K](images/accuracy_l2.png)  
*Figure 26 from thesis: L2 sampling excels at Level 1 organization.*

**Key findings:**

- Best Level 1 accuracy across all neighbor ranges
- Up to 8% improvement over baseline
- Slight Level 2 accuracy decrease shows successful Level 1 separation

#### L3 Sampling Results

![L3 A@K](images/accuracy_l3.png)  
*Figure 27 from thesis: L3 achieves the best Level 2 structure while maintaining reasonable Level 0 accuracy.*

**Key findings:**

- Excellent Level 2 accuracy (~90% up to 400 neighbors)
- Clear cat/dog separation throughout feature space
- Enables meaningful retrieval across entire embedding space

### Cross-Sampling Comparison

![Sampling Comparison](images/accuracy_comparison.png)  
*Figure 28 from thesis: FE-CS-PS trained with different sampling methods, showing A@K across all hierarchy levels.*

**Insights:**

- **Level 0**: L0 and SCHEM perform best for same-class retrieval
- **Level 1**: L2 sampling balances fine-grained and mid-level structure
- **Level 2**: L3 sampling dramatically outperforms all others (>90% accuracy)

---

## Computational Efficiency

### Training Time Comparison

| Implementation | 100 IPC | 700 IPC | 1300 IPC |
|----------------|---------|---------|----------|
| SCHEM-96       | 94.1s   | 652.9s  | 890.2s   |
| SCHEM-224      | 672.7s  | –       | –        |
| HBS-96         | 5.2s    | 5.4s    | 5.8s     |
| HBS-224        | 10.2s   | 10.4s   | 10.7s    |

*Table 1 from thesis: HBS scales dramatically better than SCHEM with dataset size.*

**Why HBS is faster:**

- SCHEM requires a forward pass through the entire dataset to compute feature space
- HBS uses hierarchy metadata to select triplets directly
- HBS time is nearly constant regardless of images per class

---

## Ablation Studies

### Impact of Normalization

![Normalization Study](images/ablation_normalization.png)  
*Figure 29 from thesis: L2 normalization of features negatively impacts accuracy.*

Contrary to the SCHEM paper, L2 normalization during training reduces performance with MobileNetV2.

### Impact of CS Weight Constraints

![CS Weight Study](images/ablation_cs_weights.png)  
*Figure 30 from thesis: Constraining CS weights to unit norm provides no benefit.*

The constraint \|\|w_c\|\|₂ = 1 used in SCHEM shows either no impact or slight degradation.

### Architecture Comparison

![Architecture Study](images/ablation_architecture.png)  
*Figure 31 from thesis: FE-CS-PS outperforms alternative architectures like PS-CS and multi-task (MT) setups.*

The sequential FE→CS→PS design performs best, avoiding the bottleneck effect of PS-CS.

---

## Repository Layout

```text
thesis-hierarchical-sampling-similarity/
├── src/
│   ├── datasets/            # Cat/Dog subset + HBS labels (L1/L2)
│   ├── models/              # FE, FE+CS, FE+CS+PS architectures; triplet & aux losses
│   ├── miners.py            # Batch-All / in-batch hard & semi-hard / dataset-level SCHEM
│   └── train.py             # Training loop, CLI args
├── data/                    # (created locally) dataset root; hierarchy JSON lives here
├── scripts/                 # convenience scripts
├── images/                  # README figures from thesis
│   ├── Fig8.png, Fig9.png, Fig10.png, Fig11.png, Fig12.png  # Hierarchy & sampling diagrams
│   ├── Fig20.png, Fig22.png                                  # t-SNE visualizations
│   ├── hierarchy_tree.png                                     # Same as Fig8
│   └── L0.png, L1.png, L2.png, L3.png                        # Sampling level diagrams
├── Makefile
├── requirements.txt
└── README.md
```

**Quick Reference: Thesis ↔ Code**

- Architecture (FE / CS / PS) — §3.2–§3.5  
  ↳ `src/models/feature_extractor.py`, `src/models/fe_cs.py`, `src/models/fe_cs_ps.py`
- Triplet objective (L_t) — §3.1, Eq. 11–14  
  ↳ `triplet_loss_all_enumerations` in `src/models/losses.py`
- Auxiliary losses (L_c, L_p) — §3.3 / §3.5
- Hierarchy levels (HBS) — §3.4, Figures 9–12  
  ↳ `make_pos_neg_masks` in `src/datasets/imagenet_hbs_dataset.py`
- Batch construction & SCHEM miner — §3.6  
  ↳ `src/miners.py` and `--mining old-hard` in `src/train.py`

---

## Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip && pip install -r requirements.txt
```

---

## Dataset Setup

Expected layout (see `data/data_layout.txt`):

```text
data/imagenet_catdog_hf/train/<classname>/*.jpg
data/imagenet_catdog_hf/validation/<classname>/*.jpg
```

Hierarchy file: `data/catdog_hierarchy.json` maps class → {L1, L2, synset}.

### Download from HuggingFace

```bash
pip install -U datasets "huggingface_hub[cli]" pyarrow tqdm
huggingface-cli login      # paste your HF token
huggingface-cli whoami     # sanity check

# Train only (default 100/train, 50/val per class):
python src/datasets/download_catdog_from_hf.py --out data/imagenet_catdog_hf

# With official validation split:
python src/datasets/download_catdog_from_hf.py --use-official-val --train-per-class 200 --val-per-class 100
```

---

## Quick Start

```bash
# Smoke test (no dataset required)
python quick_smoke2.py
# -> results/metrics.json and results/tsne.png

# Training examples
python -m src.train --arch fe_cs_ps --sampling L3 --epochs 5 --mining all
python -m src.train --arch fe_cs_ps --sampling L3 --epochs 5 --mining hard
python -m src.train --arch fe_cs_ps --sampling L3 --epochs 5 --mining old-hard --alpha 4 --beta 4 --eta 8
```

During training, the repo writes:

- `results/metrics.json` — R@K and A@K at multiple hierarchy levels (L0/L1/L2)
- `results/tsne.png` — 2-D embedding visualization

---

## Training Options

### Mining Strategies (`--mining`)

- `all` — Batch-All triplets (enumerates all valid in-batch triplets)
- `hard` — In-batch Hard (hardest negative per anchor)
- `semi-hard` — In-batch Semi-Hard (d_an ∈ (d_ap, d_ap + margin))
- `old-hard` — Dataset-level SCHEM (thesis-aligned)

### Common Flags

| Flag | Meaning        | Typical values              |
|------|----------------|-----------------------------|
| `--arch`     | Model head      | `fe`, `fe_cs`, `fe_cs_ps` |
| `--sampling` | HBS level       | `L0`, `L1`, `L2`, `L3`    |
| `--mining`   | Miner           | `all`, `hard`, `semi-hard`, `old-hard` |
| `--alpha --beta --eta` | SCHEM hyperparams | integers (e.g., 4, 4, 8) |
| `--eta-take` | SCHEM selection | `scaled`, `eta`, `half`   |
| `--epochs`   | Training epochs | 1–100                     |

---

## Research Questions Answered

1. **What are the effects of HBS?**
   - Each level creates unique feature space structures.
   - L3 provides best global organization while preserving fine-grained detail.

2. **How does HBS change feature space mapping?**
   - L2 enforces size-based separation (big vs. small animals).
   - L3 creates consistent hierarchical structure (cats vs. dogs).
   - t-SNE visualizations show clear clustering improvements.

3. **How to evaluate structured feature spaces?**
   - A@K across hierarchy levels captures global organization.
   - Cross-level metrics reveal structural quality beyond local clusters.

4. **Architecture improvements?**
   - FE-CS-PS consistently outperforms FE and FE-CS.
   - Improvements range from 3–8% depending on metric and sampling level.

5. **Computational efficiency?**
   - HBS is ~18× faster than SCHEM on small datasets.
   - HBS scales dramatically better with dataset size (nearly constant time).

---

## Troubleshooting

- **"No images found"** → Check `data/` layout; script falls back to synthetic tensors.
- **"HF download errors"** → Ensure dataset terms accepted; verify `huggingface-cli whoami`.
- **"Poor global structure"** → Try L3 sampling with FE-CS-PS architecture.
- **"SCHEM is slow"** → Lower η or use in-batch miners for faster iterations.

---

## Citation

If you use this code or ideas, please cite:

```bibtex
@mastersthesis{rothman2020sampling,
  author = {Rothman, John},
  title = {Sampling Techniques for Image Similarity},
  school = {Stiftung Universit\"at Hildesheim},
  year = {2020},
  month = {May}
}
```

---

## Future Work

- Extend to full ImageNet hierarchy (all ancestor levels)
- Test on CUB-200 with manual hierarchy annotation
- Combine SCHEM with HBS for hybrid hard sampling
- Explore progressive training (L3 → L0 refinement)
- Analyze convolutional layer activation patterns for hierarchical features

---

## License

MIT License – see `LICENSE` for details.
