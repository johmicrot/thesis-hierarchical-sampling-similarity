import torch
import torch.nn as nn

# ---------- helpers ----------

def pairwise_distances(x: torch.Tensor) -> torch.Tensor:
    """
    Squared Euclidean pairwise distances within a single set.
    x: [B, D] -> returns [B, B]
    """
    x2 = (x ** 2).sum(dim=1, keepdim=True)          # [B,1]
    d = x2 + x2.t() - 2.0 * (x @ x.t())             # [B,B]
    return torch.clamp(d, min=0.0)

def cross_distances(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Squared Euclidean distances between two sets.
    a: [A, D], b: [B, D] -> returns [A, B]
    """
    a2 = (a ** 2).sum(dim=1, keepdim=True)          # [A,1]
    b2 = (b ** 2).sum(dim=1, keepdim=True).t()      # [1,B]
    d = a2 + b2 - 2.0 * (a @ b.t())                 # [A,B]
    return torch.clamp(d, min=0.0)

# ---------- triplet losses (in-batch) ----------

def batch_all_triplet_loss(embeddings, pos_mask, neg_mask, margin=0.2):
    """
    Batch-all: use all (anchor, positive, negative) triplets allowed by masks.
    embeddings: [B, D]
    pos_mask, neg_mask: [B, B] boolean (True means allowed pair)
    """
    B = embeddings.size(0)
    D = pairwise_distances(embeddings)              # [B,B]
    d_ap = D.unsqueeze(2).expand(B, B, B)           # [B,B,B], row=a, col=p, depth=n
    d_an = D.unsqueeze(1).expand(B, B, B)           # [B,B,B]

    pos_m = pos_mask.unsqueeze(2).expand(B, B, B)
    neg_m = neg_mask.unsqueeze(1).expand(B, B, B)
    valid = (pos_m & neg_m)

    losses = torch.clamp(d_ap - d_an + margin, min=0.0) * valid.float()
    denom = torch.clamp((losses > 0).float().sum(), min=1.0)
    return losses.sum() / denom

def batch_hard_triplet_loss(embeddings, pos_mask, neg_mask, margin=0.2):
    """
    Hardest positive and closest negative per anchor (within allowed masks).
    """
    D = pairwise_distances(embeddings)              # [B,B]

    # hardest positive per anchor (max distance among allowed positives)
    pos_d = D.masked_fill(~pos_mask, -1.0)
    hardest_pos, _ = pos_d.max(dim=1)               # [B]

    # closest negative per anchor (min distance among allowed negatives)
    neg_d = D.masked_fill(~neg_mask, 1e9)
    closest_neg, _ = neg_d.min(dim=1)               # [B]

    has_pos = pos_mask.any(dim=1)
    has_neg = neg_mask.any(dim=1)
    valid = (has_pos & has_neg).float()

    losses = torch.clamp(hardest_pos - closest_neg + margin, min=0.0)
    denom = valid.sum().clamp_min(1.0)
    return (losses * valid).sum() / denom

def batch_semihard_triplet_loss(embeddings, pos_mask, neg_mask, margin=0.2):
    """
    Semi-hard negatives per FaceNet:
      pick negatives with d_an > d_ap and d_an < d_ap + margin (closest such).
    """
    D = pairwise_distances(embeddings)              # [B,B]

    # hardest positive per anchor
    pos_d = D.masked_fill(~pos_mask, -1.0)
    hardest_pos, _ = pos_d.max(dim=1)               # [B]

    # candidate negatives window: (d_ap, d_ap + m)
    lo = hardest_pos.unsqueeze(1)                   # [B,1]
    hi = (hardest_pos + margin).unsqueeze(1)        # [B,1]
    cand = neg_mask & (D > lo) & (D < hi)

    # pick closest such negative
    cand_d = D.masked_fill(~cand, 1e9)
    semi_neg, _ = cand_d.min(dim=1)                 # [B]

    has_pos = pos_mask.any(dim=1)
    has_cand = cand.any(dim=1)
    valid = (has_pos & has_cand).float()

    losses = torch.clamp(hardest_pos - semi_neg + margin, min=0.0)
    denom = valid.sum().clamp_min(1.0)
    return (losses * valid).sum() / denom

# ---------- triplet over explicit q/p/n sets (for old-hard / SCHEM) ----------

def triplet_loss_all_enumerations(z_q: torch.Tensor,
                                  z_p: torch.Tensor,
                                  z_n: torch.Tensor,
                                  margin: float = 0.2):
    """
    Enumerate all Q×P×N triplets (thesis Eq. 11–14) and average the positive hinge terms.
    z_q: [Q, D], z_p: [P, D], z_n: [N, D]
    """
    Q, P, N = z_q.size(0), z_p.size(0), z_n.size(0)
    d_qp = cross_distances(z_q, z_p)                # [Q,P]
    d_qn = cross_distances(z_q, z_n)                # [Q,N]

    dqp = d_qp.unsqueeze(2).expand(Q, P, N)         # [Q,P,N]
    dqn = d_qn.unsqueeze(1).expand(Q, P, N)         # [Q,P,N]
    hinge = torch.clamp(dqp - dqn + margin, min=0.0)

    mask = (hinge > 0).float()
    denom = mask.sum().clamp_min(1.0)
    return (hinge * mask).sum() / denom

# ---------- classification auxiliaries ----------

class LcLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()
    def forward(self, logits, targets):
        return self.ce(logits, targets)

class LpLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()
    def forward(self, parent_logits, parent_targets):
        return self.ce(parent_logits, parent_targets)
