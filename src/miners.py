from typing import List, Tuple
import random
import torch
from .datasets.imagenet_hbs_dataset import HBSDataset

@torch.no_grad()
def l2_normalize(x: torch.Tensor, dim: int = 1, eps: float = 1e-8) -> torch.Tensor:
    return x / (x.norm(p=2, dim=dim, keepdim=True).clamp_min(eps))

@torch.no_grad()
def embed_images(model, xb: torch.Tensor, arch: str) -> torch.Tensor:
    """
    Return FE embeddings only (thesis §3.2 naming).
    """
    if arch == 'fe':
        z = model(xb)
    elif arch == 'fe_cs':
        z, _ = model(xb)
    else:  # fe_cs_ps
        z, _, _ = model(xb)
    return z

@torch.no_grad()
def get_class_pool(z_q: torch.Tensor, W_cs: torch.Tensor, qp_idx: int, K: int, exclude_self: bool = True) -> List[int]:
    """
    Choose nearest class ids by cosine sim to CS weights (thesis Eq.(5)).
    z_q: [Bq,D] (L2-normalized)
    W_cs: [C,D] (L2-normalized)
    """
    sim = z_q @ W_cs.T  # [Bq,C]
    K = min(K, W_cs.size(0))
    topk = sim.topk(k=K, dim=1).indices  # [Bq,K]
    pool = set()
    for row in topk:
        for c in row.tolist():
            if exclude_self and c == qp_idx:
                continue
            pool.add(int(c))
    return list(pool)

@torch.no_grad()
def gather_candidates(ds: HBSDataset, class_ids: List[int], max_per_class: int = 0) -> List[int]:
    """
    Return dataset indices from provided class ids. If max_per_class > 0, cap per class.
    Requires HBSDataset to provide ds.class_to_indices[class_id] -> List[int].
    """
    idxs: List[int] = []
    for c in class_ids:
        pool = ds.class_to_indices.get(int(c), [])
        if max_per_class and len(pool) > max_per_class:
            pool = pool[:max_per_class]
        idxs.extend(pool)
    return idxs

@torch.no_grad()
def mine_old_hard_negatives(
    model,
    arch: str,
    ds: HBSDataset,
    device: torch.device,
    q_idx: List[int],
    qp_class: int,
    alpha: int = 4,   # number of nearest classes to consider (≈K)
    beta: int  = 4,   # oversampling factor for the candidate pool
    eta: int   = 8,   # negatives scale
    candidate_cap_per_class: int = 0,
    eta_take: str = 'scaled',  # 'scaled'=(alpha-1)*eta, 'eta'=eta, 'half'=eta//2
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Dataset-level (SCHEM-like) hard mining that mirrors the tested TF behavior,
    now with a configurable selection policy (eta_take).

    Steps:
      1) Embed queries z_q and L2-normalize
      2) Use CS weights as Class Signatures W (L2-normalize) to pick nearest classes Pc
      3) Gather all images from Pc as candidates
      4) Embed candidates once; compute similarity to queries
      5) Take top beta*(alpha-1)*eta by max-over-queries similarity
      6) Select 'take' negatives:
            - scaled: (alpha-1)*eta   (default; “correct” selection)
            - eta:    eta
            - half:   eta//2          (legacy parity)
    """
    model.eval()

    # 1) Query features
    xb_q = torch.stack([ds[i][0] for i in q_idx]).to(device)  # [Bq,3,H,W]
    z_q  = embed_images(model, xb_q, arch)                    # [Bq,D]
    z_q  = l2_normalize(z_q, dim=1)

    # 2) CS weights as Class Signatures W
    if arch == 'fe':
        # Fallback: approximate with mean query feature (rarely used)
        W = l2_normalize(z_q.mean(0, keepdim=True), dim=1)  # [1,D]
    elif arch == 'fe_cs':
        W = model.cs.weight.detach().clone()                 # [C,D]
    else:
        W = model.cs.weight.detach().clone()                 # [C,D]
    W = l2_normalize(W, dim=1)

    # 3) Nearest classes Pc
    Pc = get_class_pool(z_q, W, qp_idx=qp_class, K=alpha, exclude_self=True)

    # 4) Candidate indices from Pc
    cand_idx = gather_candidates(ds, Pc, max_per_class=candidate_cap_per_class)
    if len(cand_idx) == 0:
        # fallback to all classes != qp_class
        cand_idx = [i for c, arr in ds.class_to_indices.items() if c != qp_class for i in arr]
    if len(cand_idx) == 0:
        # ultimate fallback: synthetic
        xn = torch.stack([ds[(q_idx[0] + i) % len(ds)][0] for i in range(max(eta, 2))]).to(device)
        yn = torch.tensor([(qp_class + 1) % len(ds.classes)] * xn.size(0), device=device)
        return xn, yn

    # 5) Embed candidates in chunks to avoid OOM
    feats_list = []
    bs = 256
    for s in range(0, len(cand_idx), bs):
        xb = torch.stack([ds[i][0] for i in cand_idx[s:s+bs]]).to(device)
        z  = embed_images(model, xb, arch)
        feats_list.append(l2_normalize(z, dim=1).cpu())
    Zc = torch.cat(feats_list, dim=0)                # [Nc,D]

    # 6) Rank by max similarity across queries; select negatives
    # top pool size:
    max_sim = (z_q @ Zc.to(device).T).max(dim=0).values  # [Nc]
    pool_k = min(int(beta * max(1, (alpha - 1)) * eta), max_sim.numel())
    topk = torch.topk(max_sim, k=pool_k).indices.cpu().tolist()

    # selection policy
    if len(topk) == 0:
        take = min(max(1, (alpha - 1) * eta), Zc.size(0))
        sel = list(range(take))
    else:
        if eta_take == 'half':
            take = max(1, eta // 2)
        elif eta_take == 'eta':
            take = max(1, eta)
        else:  # 'scaled'
            take = max(1, (alpha - 1) * eta)
        take = min(take, len(topk))
        sel = random.sample(topk, k=take)

    sel_idx = [cand_idx[i] for i in sel]
    xn = torch.stack([ds[i][0] for i in sel_idx]).to(device)
    yn = torch.tensor([ds.samples[i][1] for i in sel_idx], device=device)
    return xn, yn
