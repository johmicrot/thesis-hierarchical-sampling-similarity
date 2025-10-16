
import os, json, torch
from src.models.feature_extractor import create_backbone
from src.utils import compute_knn_metrics, tsne_plot
import numpy as np

C=8; N_per=5; N=C*N_per; D=16
torch.manual_seed(0)
backbone = create_backbone(embedding_dim=D); backbone.eval()
X = torch.rand(N,3,96,96)
with torch.no_grad(): Z = backbone(X)
y = torch.tensor(np.repeat(np.arange(C), N_per))
os.makedirs('results', exist_ok=True)
metrics = compute_knn_metrics(Z, y, Ks=(1,5))
with open('results/metrics.json','w') as f: json.dump(metrics,f,indent=2)
tsne_plot(Z, y, 'PCA quick smoke', 'results/tsne.png')
print('OK')
