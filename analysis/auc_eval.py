import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import torch, numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch.nn.functional import softmax
from tqdm import tqdm

from models.pointconv import PointConvClassifier
from train_pointconv import load_dataframe, make_loader

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Device: {device}", flush=True)

ckpt_path = "checkpoints/best_pointconv.pth"
ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
n_classes    = ckpt["n_classes"]
n_points     = ckpt.get("n_points", 1024)
pos_dim      = ckpt.get("pos_dim", 0)
label_to_idx = ckpt.get("label_to_idx")

cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "hf_neuprint_optic_lobe")
df = load_dataframe(cache_dir)
if label_to_idx is None:
    unique_labels = sorted(df["type"].unique())
    label_to_idx  = {lbl: i for i, lbl in enumerate(unique_labels)}

trainval_df, test_df = train_test_split(
    df, test_size=0.1, stratify=df["type"], random_state=42
)
print(f"Test set size: {len(test_df)}", flush=True)

model = PointConvClassifier(num_classes=n_classes, n_points=n_points, pos_dim=pos_dim).to(device)
model.load_state_dict(ckpt["model_state"])
model.eval()

test_loader = make_loader(test_df, label_to_idx, n_points, 32, 0, False, False, None)

all_probs, all_targets = [], []
with torch.no_grad():
    for pts, pos, labels in tqdm(test_loader, desc="Test"):
        pts, pos, labels = pts.to(device), pos.to(device), labels.to(device)
        logits = model(pts, pos)
        probs  = softmax(logits, dim=1).cpu().numpy()
        all_probs.extend(probs)
        all_targets.extend(labels.cpu().numpy())

all_probs   = np.array(all_probs)
all_targets = np.array(all_targets)

auc_macro    = roc_auc_score(all_targets, all_probs, multi_class="ovr", average="macro")
auc_weighted = roc_auc_score(all_targets, all_probs, multi_class="ovr", average="weighted")
print(f"\nAUC-ROC (macro OvR):    {auc_macro:.4f}")
print(f"AUC-ROC (weighted OvR): {auc_weighted:.4f}")
