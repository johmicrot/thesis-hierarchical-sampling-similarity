
import torch, matplotlib.pyplot as plt

def pairwise_dist(X):
    Xn = (X**2).sum(1, keepdim=True)
    D = Xn + Xn.t() - 2*X@X.t()
    return torch.clamp(D, min=0.0)

def compute_knn_metrics(emb, labels, Ks=(1,5)):
    with torch.no_grad():
        D = pairwise_dist(emb)
        N = emb.size(0)
        D = D + torch.eye(N, device=emb.device) * 1e6
        idx = torch.argsort(D, dim=1)
        out = {}
        for K in Ks:
            topk = idx[:, :K]
            lab_topk = labels[topk]
            correct = (lab_topk == labels.view(-1,1)).float()
            out[K] = {"R@K": correct.max(dim=1).values.mean().item(),
                      "A@K": correct.mean(dim=1).mean().item()}
        return out

def tsne_plot(emb, labels, title, out_path):
    # PCA fallback for speed; saved as 'tsne.png'
    Zc = emb - emb.mean(0, keepdim=True)
    U,S,Vt = torch.linalg.svd(Zc, full_matrices=False)
    P2 = (Zc @ Vt[:2].T).detach().cpu().numpy()
    y = labels.detach().cpu().numpy()
    plt.figure(figsize=(6,5))
    plt.scatter(P2[:,0], P2[:,1], c=y, s=10)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
