
import torch.nn as nn
from .feature_extractor import create_backbone

class FE_CS_PS(nn.Module):
    def __init__(self, num_classes: int, num_parents: int, embedding_dim: int = 128):
        super().__init__()
        self.backbone = create_backbone(embedding_dim)
        self.cs = nn.Linear(embedding_dim, num_classes, bias=False)
        self.ps = nn.Linear(num_classes, num_parents, bias=False)
    def forward(self, x):
        feat = self.backbone(x)
        z_out = self.cs(feat)
        logits_p = self.ps(z_out)
        return feat, z_out, logits_p
