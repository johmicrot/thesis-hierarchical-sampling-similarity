
import torch
import torch.nn as nn

def _simple_cnn(out_dim: int = 128):
    layers = []
    def block(in_ch, out_ch):
        return [
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        ]
    layers += block(3, 32)
    layers += block(32, 64)
    layers += block(64, 128)
    layers += block(128, 256)
    body = nn.Sequential(*layers)
    head = nn.Sequential(
        nn.AdaptiveAvgPool2d((1,1)),
        nn.Flatten(),
        nn.Linear(256, out_dim)
    )
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = body
            self.head = head
        def forward(self, x):
            x = self.body(x)
            z = self.head(x)
            return z
    return Net()

class Backbone(nn.Module):
    def __init__(self, out_dim: int = 128):
        super().__init__()
        try:
            from torchvision import models
            m = models.mobilenet_v2(weights=None)
            self.features = m.features
            self.pool = nn.AdaptiveAvgPool2d((1,1))
            self.proj = nn.Linear(1280, out_dim, bias=True)
            self.use_tv = True
        except Exception:
            self.net = _simple_cnn(out_dim)
            self.use_tv = False
    def forward(self, x):
        if self.use_tv:
            x = self.features(x)
            x = self.pool(x)
            x = torch.flatten(x, 1)
            z = self.proj(x)
            return z
        else:
            return self.net(x)

def create_backbone(embedding_dim: int = 128):
    return Backbone(out_dim=embedding_dim)
