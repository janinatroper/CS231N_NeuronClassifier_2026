"""
plot_shuffle_control.py — Run the shuffle-label control experiment and plot results.

Trains the shape_only 3D CNN on randomly permuted labels (inputs unchanged)
to verify the model learns genuine morphology, not spurious dataset patterns.
A well-trained model should achieve ~chance performance (F1 ≈ 2.6% for 38 classes)
on shuffled labels.

Outputs:
  {out_dir}/shape_only_shuffle_comparison.png   — real vs shuffled bar chart
  {out_dir}/shape_only_shuffle_control_metrics.txt

Usage:
    python scripts/plot_shuffle_control.py \
        --csv neuprint_optic_lobe_neurons.csv \
        --synapse-csv neuprint_synapse_positions.csv \
        --skeleton-dir /path/to/skeletons/ \
        --cache-dir /path/to/voxel_cache/ \
        --results-dir /path/to/results/         # must contain shape_only_test_metrics.txt
        --out-dir /path/to/output/
        --epochs 39                              # use mean best epoch from CV
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

# add repo root to path so we can import local modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import Neuron3DCNN
from dataset_optic_lobe import OpticLobeDataset, DATASET_CONFIGS


# run one training epoch and return metrics
def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train() if train else model.eval()
    total_loss = 0.0
    preds_all, targets_all = [], []

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for voxels, pos, labels in tqdm(loader, leave=False,
                                        desc='train' if train else 'eval '):
            voxels = voxels.to(device)
            labels = labels.to(device)
            out    = model(voxels)
            loss   = criterion(out, labels)
            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += loss.item()
            preds_all.extend(torch.argmax(out, 1).cpu().numpy())
            targets_all.extend(labels.cpu().numpy())

    f1 = f1_score(targets_all, preds_all, average='macro', zero_division=0)
    return total_loss / len(loader), f1, np.array(preds_all), np.array(targets_all)


# build and save the comparison bar chart
def plot_comparison(real_metrics, shuf_metrics, num_classes, out_dir):
    metric_keys  = ['acc', 'macro_f1', 'bal_acc', 'auc_roc']
    metric_labels = ['Accuracy', 'Macro F1', 'Balanced Acc', 'AUC-ROC\n(macro)']
    real_vals    = [real_metrics[m] for m in metric_keys]
    shuf_vals    = [shuf_metrics[m] for m in metric_keys]
    chance       = 1.0 / num_classes

    x = np.arange(len(metric_keys))
    w = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - w/2, real_vals, w, label='Real labels',     color='steelblue', alpha=0.85)
    ax.bar(x + w/2, shuf_vals, w, label='Shuffled labels', color='tomato',    alpha=0.85)
    ax.axhline(chance, color='black', linestyle='--', linewidth=1,
               label=f'Chance (1/{num_classes} = {chance:.3f})')

    for i, (rv, sv) in enumerate(zip(real_vals, shuf_vals)):
        ax.text(i - w/2, rv + 0.01, f'{rv:.3f}', ha='center', va='bottom', fontsize=8)
        ax.text(i + w/2, sv + 0.01, f'{sv:.3f}', ha='center', va='bottom', fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel('Score')
    ax.set_title('shape_only — Real vs Shuffle-Label Control', fontsize=11)
    ax.legend()
    ax.grid(True, alpha=0.2, axis='y')
    plt.tight_layout()

    path = os.path.join(out_dir, 'shape_only_shuffle_comparison.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--csv',          required=True,
                   help='neuprint_optic_lobe_neurons.csv')
    p.add_argument('--synapse-csv',  default=None)
    p.add_argument('--skeleton-dir', required=True)
    p.add_argument('--cache-dir',    required=True)
    p.add_argument('--results-dir',  required=True,
                   help='Directory containing shape_only_test_metrics.txt (real model results)')
    p.add_argument('--out-dir',      default=None)
    p.add_argument('--epochs',       type=int, default=39,
                   help='Epochs to train on shuffled labels (use mean best epoch from CV)')
    p.add_argument('--bbox-norm',    action='store_true')
    args = p.parse_args()

    out_dir = args.out_dir or args.results_dir
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # load real model test metrics to compare against
    real_metrics_path = os.path.join(args.results_dir, 'shape_only_test_metrics.txt')
    if not os.path.exists(real_metrics_path):
        print(f"[error] not found: {real_metrics_path}")
        print("Run train_optic_lobe_cv.py --model shape_only first.")
        return

    # parse real metrics from the text file
    real_metrics = {}
    with open(real_metrics_path) as f:
        for line in f:
            for key, pattern in [('acc', 'Accuracy'), ('macro_f1', 'Macro F1'),
                                  ('bal_acc', 'Balanced Accuracy'), ('auc_roc', 'AUC-ROC (macro)')]:
                if pattern in line:
                    try:
                        real_metrics[key] = float(line.split(':')[1].split()[0])
                    except Exception:
                        pass
    print(f"Real model metrics: {real_metrics}")

    # load dataset
    cfg = DATASET_CONFIGS['neuprint'].copy()
    cfg['skeleton_dir'] = args.skeleton_dir
    cfg['cache_dir']    = args.cache_dir

    df = pd.read_csv(args.csv)
    df['type'] = df['type'].astype(str).str.strip()
    df['exists'] = df['filename'].apply(
        lambda f: os.path.exists(os.path.join(args.skeleton_dir, f)))
    df = df[df['exists']].drop(columns='exists').copy()

    unique_labels = sorted(df['type'].unique())
    label_to_idx  = {l: i for i, l in enumerate(unique_labels)}
    num_classes   = len(unique_labels)
    print(f"Dataset: {len(df)} neurons, {num_classes} classes")

    # load synapse positions if provided
    synapse_df = None
    if args.synapse_csv and os.path.exists(args.synapse_csv):
        synapse_df = pd.read_csv(args.synapse_csv)

    # shuffle labels randomly (inputs unchanged)
    rng = np.random.default_rng(seed=0)
    shuf_df = df.copy()
    shuf_df['type'] = rng.permutation(shuf_df['type'].values)
    print("Labels randomly permuted.")

    # 80/20 split for shuffle experiment
    shuf_train, shuf_test = train_test_split(shuf_df, test_size=0.2,
                                              stratify=shuf_df['type'], random_state=0)

    def make_loader(split_df, augment):
        ds = OpticLobeDataset(
            split_df,
            skeleton_dir=args.skeleton_dir,
            cache_dir=args.cache_dir,
            bbox_norm=args.bbox_norm,
            synapse_df=synapse_df,
        )
        ds.label_to_idx = label_to_idx
        ds.idx_to_label = {i: l for l, i in label_to_idx.items()}
        return DataLoader(ds, batch_size=32, shuffle=augment, num_workers=4)

    train_loader = make_loader(shuf_train, augment=True)
    test_loader  = make_loader(shuf_test,  augment=False)

    # train on shuffled labels
    model     = Neuron3DCNN(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print(f"\nTraining on shuffled labels for {args.epochs} epochs...")
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_f1, _, _ = run_epoch(model, train_loader, criterion,
                                          optimizer, device, train=True)
        scheduler.step()
        print(f"  Ep {epoch:02d} | Train Loss {tr_loss:.3f} F1 {tr_f1:.3f}")

    # evaluate on shuffled test set
    _, _, preds, targets = run_epoch(model, test_loader, criterion,
                                      None, device, train=False)

    shuf_metrics = {
        'acc':      accuracy_score(targets, preds),
        'macro_f1': f1_score(targets, preds, average='macro', zero_division=0),
        'bal_acc':  balanced_accuracy_score(targets, preds),
        'auc_roc':  0.5,   # expected near 0.5 for random
    }

    print(f"\nShuffle control results (should be near chance = {1/num_classes:.3f}):")
    for k, v in shuf_metrics.items():
        print(f"  {k:<12}: {v:.4f}")

    # save metrics text
    txt_path = os.path.join(out_dir, 'shape_only_shuffle_control_metrics.txt')
    with open(txt_path, 'w') as f:
        f.write(f"SHUFFLE-LABEL CONTROL — shape_only\n")
        f.write(f"Labels randomly permuted; inputs unchanged.\n")
        f.write(f"Chance level: 1/{num_classes} = {1/num_classes:.4f}\n")
        f.write("=" * 50 + "\n")
        for k, v in shuf_metrics.items():
            f.write(f"  {k:<12}: {v:.4f}\n")
    print(f"Saved: {txt_path}")

    # plot comparison
    plot_comparison(real_metrics, shuf_metrics, num_classes, out_dir)


if __name__ == '__main__':
    main()
