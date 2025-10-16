
import os, json, torch
from torch.utils.data import Dataset

import re

def _slug(s: str) -> str:
    return re.sub(r'[^a-z0-9]+', '_', s.lower()).strip('_')

class HBSDataset(Dataset):
    def __init__(self, data_root: str, split: str, hierarchy_path: str, image_size: int = 96, synthetic_count: int = 50):
        super().__init__()
        self.data_root, self.split, self.image_size = data_root, split, image_size
        with open(hierarchy_path, 'r') as f: self.hierarchy = json.load(f)
        self.classes = sorted(list(self.hierarchy.keys()))
        self.class_to_idx = {c:i for i,c in enumerate(self.classes)}
        self.parent1_set = sorted({ self.hierarchy[c]['L1'] for c in self.classes })
        self.parent2_set = sorted({ self.hierarchy[c]['L2'] for c in self.classes })
        self.parent1_to_idx = {p:i for i,p in enumerate(self.parent1_set)}
        self.parent2_to_idx = {p:i for i,p in enumerate(self.parent2_set)}
        self.samples = []
        # thesis §3.6: keep per-class index lists for candidate pools (Jp, Jn)
        self.class_to_indices = {i: [] for i in range(len(self.classes))}
        root_split = os.path.join(data_root, split)
        has_real = False
        for c in self.classes:
            class_dir = os.path.join(root_split, c)
            imgs = []
            if os.path.isdir(class_dir):
                for fn in os.listdir(class_dir):
                    if fn.lower().endswith(('.jpg','.jpeg','.png','.bmp')):
                        imgs.append(os.path.join(class_dir, fn))
            if imgs:
                has_real = True
                for p in imgs:
                    self.samples.append((p, self.class_to_idx[c], self.parent1_to_idx[self.hierarchy[c]['L1']], self.parent2_to_idx[self.hierarchy[c]['L2']]))
        if not has_real:
            for c in self.classes:
                for i in range(synthetic_count):
                    self.samples.append((None, self.class_to_idx[c], self.parent1_to_idx[self.hierarchy[c]['L1']], self.parent2_to_idx[self.hierarchy[c]['L2']]))
        self.synthetic = not has_real

        # Build per-class index lists (used by old-hard miner; thesis §3.6)
        for idx, (_, y, _, _) in enumerate(self.samples):
            self.class_to_indices[y].append(idx)

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        _, y, p1, p2 = self.samples[idx]
        rng = torch.Generator().manual_seed(y * 10 + (idx % 1000))
        x = torch.rand(3, self.image_size, self.image_size, generator=rng)
        return x, y, p1, p2

def make_pos_neg_masks(y_class, y_p1, y_p2, level: str):
    import torch
    B = y_class.shape[0]
    y_class = y_class.view(B,1); y_p1 = y_p1.view(B,1); y_p2 = y_p2.view(B,1)
    eq_class = (y_class == y_class.t()); eq_p1 = (y_p1 == y_p1.t()); eq_p2 = (y_p2 == y_p2.t())
    eye = torch.eye(B, dtype=torch.bool, device=y_class.device)
    if level == 'L0':
        pos = eq_class & (~eye); neg = (~eq_class)
    elif level == 'L1':
        pos = eq_class & (~eye); neg = (~eq_class) & (eq_p1)
    elif level == 'L2':
        pos = (eq_p1) & (~eye);  neg = (~eq_p1) & (eq_p2)
    elif level == 'L3':
        pos = (eq_p2) & (~eye);  neg = (~eq_p2)
    else:
        raise ValueError(f"Unknown level {level}")
    return pos, neg
