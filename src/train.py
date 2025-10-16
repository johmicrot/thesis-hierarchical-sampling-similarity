import argparse, os, json, torch
from torch.utils.data import DataLoader

from src.datasets.imagenet_hbs_dataset import HBSDataset, make_pos_neg_masks
from src.models.fe_cs import FE_CS
from src.models.fe_cs_ps import FE_CS_PS
from src.models.feature_extractor import create_backbone
from src.models.losses import (
    batch_all_triplet_loss,
    batch_hard_triplet_loss,
    batch_semihard_triplet_loss,
    triplet_loss_all_enumerations,
    LcLoss, LpLoss,
)
from src.utils import compute_knn_metrics, tsne_plot
from src.miners import mine_old_hard_negatives

# ---- minimal helper to create a hierarchy file if missing (used for synthetic runs) ----
def ensure_hierarchy(path):
    if os.path.exists(path): return
    hier = {
        "siamese_cat": {"L1": "small_cat", "L2": "cat", "synset":"n02121808"},
        "tabby_cat":   {"L1": "small_cat", "L2": "cat", "synset":"n02123045"},
        "tiger_cat":   {"L1": "big_cat",   "L2": "cat", "synset":"n02123159"},
        "persian_cat": {"L1": "small_cat", "L2": "cat", "synset":"n02123394"},
        "wolfdog":     {"L1": "big_dog",   "L2": "dog", "synset":"n02115913"},
        "sheepdog":    {"L1": "big_dog",   "L2": "dog", "synset":"n02109961"},
        "toy_poodle":  {"L1": "small_dog", "L2": "dog", "synset":"n02113624"},
        "chihuahua":   {"L1": "small_dog", "L2": "dog", "synset":"n02085620"},
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f: json.dump(hier, f, indent=2)

def build_model(arch, num_classes, num_parents, embedding_dim=128):
    if arch == 'fe':
        class FEOnly(torch.nn.Module):
            def __init__(self): super().__init__(); self.backbone = create_backbone(embedding_dim)
            def forward(self, x): return self.backbone(x)
        return FEOnly(), None, None
    elif arch == 'fe_cs':
        return FE_CS(num_classes=num_classes, embedding_dim=embedding_dim), LcLoss(), None
    elif arch == 'fe_cs_ps':
        return FE_CS_PS(num_classes=num_classes, num_parents=num_parents, embedding_dim=embedding_dim), LcLoss(), LpLoss()
    else:
        raise ValueError("unknown arch")

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arch', choices=['fe','fe_cs','fe_cs_ps'], default='fe_cs_ps')
    p.add_argument('--sampling', choices=['L0','L1','L2','L3'], default='L3')
    p.add_argument('--mining', choices=['all','hard','semi-hard','old-hard'], default='all')
    p.add_argument('--data-root', default='data')
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--embedding-dim', type=int, default=64)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')

    # SCHEM miner hyperparameters
    p.add_argument('--alpha', type=int, default=4)  # nearest classes considered
    p.add_argument('--beta',  type=int, default=4)  # oversampling factor for the top pool
    p.add_argument('--eta',   type=int, default=8)  # negatives scale
    p.add_argument('--eta-take', choices=['scaled','eta','half'], default='scaled')  # selection policy

    args = p.parse_args()

    # choose triplet loss for the default in-batch loop
    if args.mining == 'hard':
        def triplet_loss_fn(emb, pos, neg): return batch_hard_triplet_loss(emb, pos, neg, margin=0.2)
    elif args.mining == 'semi-hard':
        def triplet_loss_fn(emb, pos, neg): return batch_semihard_triplet_loss(emb, pos, neg, margin=0.2)
    else:
        def triplet_loss_fn(emb, pos, neg): return batch_all_triplet_loss(emb, pos, neg, margin=0.2)

    hier_path = os.path.join(args.data_root, 'catdog_hierarchy.json')
    ensure_hierarchy(hier_path)

    train_ds = HBSDataset(args.data_root, 'train', hier_path, image_size=96, synthetic_count=10)
    test_ds  = HBSDataset(args.data_root, 'test',  hier_path, image_size=96, synthetic_count=5)

    num_classes = len(train_ds.classes)
    num_parents = len(train_ds.parent2_set)
    model, lc_loss_fn, lp_loss_fn = build_model(args.arch, num_classes, num_parents, args.embedding_dim)
    model = model.to(args.device)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)

    # === OLD-HARD TRAINING LOOP (dataset-level SCHEM) ===
    if args.mining == 'old-hard':
        import random
        model.train()
        classes = list(range(num_classes))
        for epoch in range(args.epochs):
            random.shuffle(classes)
            for qp_class in classes:
                # query/positive counts per step (heuristic)
                qpn = max(4, args.batch_size // 6)

                # -- build Q indices from chosen class
                cand_q = train_ds.class_to_indices.get(qp_class, [])
                if len(cand_q) < qpn:
                    continue
                q_idx = random.sample(cand_q, qpn)

                # -- build P pool per HBS level
                if args.sampling in ['L0','L1']:
                    # positives from same class
                    p_pool = cand_q
                elif args.sampling == 'L2':
                    # positives share L1 parent
                    l1 = train_ds.parent1_to_idx[ train_ds.hierarchy[ train_ds.classes[qp_class] ]['L1'] ]
                    p_pool = []
                    for c in range(num_classes):
                        c_l1 = train_ds.parent1_to_idx[ train_ds.hierarchy[ train_ds.classes[c] ]['L1'] ]
                        if c_l1 == l1:
                            p_pool += train_ds.class_to_indices.get(c, [])
                else:
                    # L3: positives share L2 parent (species)
                    l2 = train_ds.parent2_to_idx[ train_ds.hierarchy[ train_ds.classes[qp_class] ]['L2'] ]
                    p_pool = []
                    for c in range(num_classes):
                        c_l2 = train_ds.parent2_to_idx[ train_ds.hierarchy[ train_ds.classes[c] ]['L2'] ]
                        if c_l2 == l2:
                            p_pool += train_ds.class_to_indices.get(c, [])

                if len(p_pool) < qpn:
                    continue
                p_idx = random.sample(p_pool, qpn)

                # -- mine N using dataset-level SCHEM miner
                xn, yn = mine_old_hard_negatives(
                    model, args.arch, train_ds, args.device, q_idx, qp_class,
                    alpha=args.alpha, beta=args.beta, eta=args.eta, eta_take=args.eta_take
                )

                # --- Forward FE embeddings for q/p/n
                xq = torch.stack([train_ds[i][0] for i in q_idx]).to(args.device)
                xp = torch.stack([train_ds[i][0] for i in p_idx]).to(args.device)
                yq = torch.tensor([train_ds.samples[i][1] for i in q_idx], device=args.device)
                yp = torch.tensor([train_ds.samples[i][1] for i in p_idx], device=args.device)

                model.train(); opt.zero_grad()
                if args.arch == 'fe':
                    z_q = model(xq); z_p = model(xp); z_n = model(xn)
                    logits_c = None; logits_p = None
                elif args.arch == 'fe_cs':
                    z_q, logits_q = model(xq)
                    z_p, logits_p_ = model(xp)
                    z_n, logits_n_ = model(xn)
                    logits_c = torch.cat([logits_q, logits_p_, logits_n_], dim=0)
                    logits_p = None
                else:
                    z_q, logits_q, logits_pq = model(xq)
                    z_p, logits_p_, logits_pp = model(xp)
                    z_n, logits_n_, logits_pn = model(xn)
                    logits_c = torch.cat([logits_q, logits_p_, logits_n_], dim=0)
                    logits_p = torch.cat([logits_pq, logits_pp, logits_pn], dim=0)

                # Triplet over all enumerations (Q×P×N)
                Lt = triplet_loss_all_enumerations(z_q, z_p, z_n, margin=0.2)

                # Aux losses
                Laux = 0.0
                if logits_c is not None:
                    y_all = torch.cat([yq, yp, yn], dim=0)
                    Laux = Laux + lc_loss_fn(logits_c, y_all)
                if (logits_p is not None) and hasattr(train_ds, 'parent2_to_idx'):
                    def p2_of_class_id(cid):
                        return train_ds.parent2_to_idx[ train_ds.hierarchy[ train_ds.classes[cid] ]['L2'] ]
                    py_all = torch.tensor([p2_of_class_id(int(c)) for c in y_all], device=args.device)
                    Laux = Laux + lp_loss_fn(logits_p, py_all)

                (Lt + Laux).backward()
                opt.step()

    else:
        # === DEFAULT IN-BATCH TRAINING LOOP (all / hard / semi-hard) ===
        if args.epochs > 0:
            for epoch in range(args.epochs):
                model.train()
                for xb, yb, p1b, p2b in loader:
                    xb = xb.to(args.device); yb = yb.to(args.device)
                    p1b = p1b.to(args.device); p2b = p2b.to(args.device)
                    opt.zero_grad()

                    pos, neg = make_pos_neg_masks(yb, p1b, p2b, args.sampling)

                    if args.arch == 'fe':
                        feat = model(xb)
                        loss = triplet_loss_fn(feat, pos, neg)
                    elif args.arch == 'fe_cs':
                        feat, logits_c = model(xb)
                        loss = triplet_loss_fn(feat, pos, neg) + LcLoss()(logits_c, yb)
                    else:
                        feat, logits_c, logits_p = model(xb)
                        loss = (triplet_loss_fn(feat, pos, neg)
                                + LcLoss()(logits_c, yb)
                                + LpLoss()(logits_p, p2b))
                    loss.backward()
                    opt.step()

    # ---- quick eval on test set ----
    def embed_all(ds):
        ld = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0)
        feats, labs = [], []
        with torch.no_grad():
            for xb, yb, _, _ in ld:
                xb = xb.to(args.device)
                if args.arch == 'fe':
                    feat = model(xb)
                elif args.arch == 'fe_cs':
                    feat, _ = model(xb)
                else:
                    feat, _, _ = model(xb)
                feats.append(feat.cpu()); labs.append(yb)
        import torch as T
        return T.cat(feats, 0), T.cat(labs, 0)

    os.makedirs('results', exist_ok=True)
    emb_test, y_test = embed_all(test_ds)
    metrics = compute_knn_metrics(emb_test, y_test, Ks=(1,5))
    with open('results/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    tsne_plot(emb_test, y_test, f"Embedding ({args.arch}, {args.sampling})", 'results/tsne.png')
    print("Saved: results/metrics.json and results/tsne.png")

if __name__ == '__main__':
    main()
