import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (f1_score, balanced_accuracy_score,
                             accuracy_score, roc_auc_score,
                             classification_report, confusion_matrix)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import label_binarize
import numpy as np
from tqdm import tqdm
import os
import json
import sys
from datetime import datetime

import pandas as pd
from torch.utils.data import DataLoader

from dataset_pos import NeuronDataset
from model_pos import Neuron3DCNN

LOG_DIR = '/oak/stanford/groups/trc/data/Janina/MedullaClassifier/kfold_results'
os.makedirs(LOG_DIR, exist_ok=True)

RUN_ID = datetime.now().strftime('%Y%m%d_%H%M%S')
LOG_TXT  = os.path.join(LOG_DIR, f'kfold_pos_run_{RUN_ID}.txt')
LOG_JSON = os.path.join(LOG_DIR, f'kfold_pos_run_{RUN_ID}.json')

class Tee:
    """Writes to both stdout and a log file simultaneously."""
    def __init__(self, path):
        self.terminal = sys.stdout
        self.log = open(path, 'w', buffering=1)
    def write(self, msg):
        self.terminal.write(msg)
        self.log.write(msg)
    def flush(self):
        self.terminal.flush()
        self.log.flush()

sys.stdout = Tee(LOG_TXT)
sys.stderr = sys.stdout


def compute_metrics(targets, preds, probs, label_names):
    acc     = accuracy_score(targets, preds)
    bal_acc = balanced_accuracy_score(targets, preds)
    macro_f1 = f1_score(targets, preds, average='macro', zero_division=0)
    weighted_f1 = f1_score(targets, preds, average='weighted', zero_division=0)

    # AUC-ROC (macro OvR)
    n_classes = probs.shape[1]
    targets_bin = label_binarize(targets, classes=list(range(n_classes)))
    try:
        auc = roc_auc_score(targets_bin, probs, average='macro', multi_class='ovr')
    except ValueError:
        auc = float('nan')

    per_class = classification_report(
        targets, preds,
        target_names=label_names,
        output_dict=True,
        zero_division=0
    )

    return {
        'accuracy': acc,
        'balanced_accuracy': bal_acc,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'auc_roc': auc,
        'per_class': per_class,
        'confusion_matrix': confusion_matrix(targets, preds).tolist()
    }


def train_one_fold(train_df, val_df, label_to_idx, device, epochs=20, batch_size=16):
    num_classes = len(label_to_idx)

    # Class weights from training fold only
    total = len(train_df)
    counts = train_df['type'].value_counts().to_dict()
    unique_labels = sorted(label_to_idx.keys())
    weights = []
    for label in unique_labels:
        count = counts.get(label, 0)
        weights.append(1.0 if count == 0 else total / (num_classes * count))
    class_weights = torch.clamp(torch.tensor(weights, dtype=torch.float32), max=5.0).to(device)

    train_dataset = NeuronDataset(train_df, swc_dir='swc_data', augment=True)
    val_dataset   = NeuronDataset(val_df,   swc_dir='swc_data', augment=False)
    train_dataset.label_to_idx = label_to_idx
    val_dataset.label_to_idx   = label_to_idx

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,  num_workers=2)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=2)

    model     = Neuron3DCNN(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=0.0003, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_f1    = 0.0
    best_state = None
    fold_history = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for data, pos, target in tqdm(train_loader, desc=f"  Epoch {epoch} Train", leave=False):
            data, pos, target = data.to(device), pos.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data, pos)
            loss = criterion(output, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += loss.item()

        model.eval()
        val_loss, val_preds, val_targets, val_probs = 0.0, [], [], []
        with torch.no_grad():
            for data, pos, target in tqdm(val_loader, desc=f"  Epoch {epoch} Val", leave=False):
                data, pos, target = data.to(device), pos.to(device), target.to(device)
                output = model(data, pos)
                val_loss += criterion(output, target).item()
                probs = torch.softmax(output, dim=1)
                _, preds = torch.max(output, 1)
                val_preds.extend(preds.cpu().numpy())
                val_targets.extend(target.cpu().numpy())
                val_probs.extend(probs.cpu().numpy())

        val_f1  = f1_score(val_targets, val_preds, average='macro', zero_division=0)
        val_bal = balanced_accuracy_score(val_targets, val_preds)
        avg_train_loss = running_loss / len(train_loader)
        avg_val_loss   = val_loss / len(val_loader)
        lr = scheduler.get_last_lr()[0]

        print(f"  Epoch {epoch:02d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | F1: {val_f1:.4f} | Bal Acc: {val_bal:.4f} | LR: {lr:.6f}")
        fold_history.append({'epoch': epoch, 'train_loss': avg_train_loss,
                             'val_loss': avg_val_loss, 'val_f1': val_f1,
                             'val_bal_acc': val_bal, 'lr': lr})

        if val_f1 > best_f1:
            best_f1    = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        scheduler.step()

    # Evaluate best model on val fold
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    val_preds, val_targets, val_probs = [], [], []
    with torch.no_grad():
        for data, pos, target in val_loader:
            data, pos, target = data.to(device), pos.to(device), target.to(device)
            output = model(data, pos)
            probs = torch.softmax(output, dim=1)
            _, preds = torch.max(output, 1)
            val_preds.extend(preds.cpu().numpy())
            val_targets.extend(target.cpu().numpy())
            val_probs.extend(probs.cpu().numpy())

    return model, np.array(val_preds), np.array(val_targets), np.array(val_probs), fold_history


def run_kfold(k=5, epochs=20, batch_size=16):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"{'='*60}")
    print(f"K-Fold Cross Validation  |  K={k}  |  Epochs={epochs}")
    print(f"Run ID: {RUN_ID}")
    print(f"Device: {device}")
    print(f"Logs:   {LOG_TXT}")
    print(f"{'='*60}\n")

    # Load and filter data
    df = pd.read_csv('filtered_visual_neuron_types.csv')
    df['type'] = df['type'].astype(str).str.strip()
    existing = set(f.replace('.swc', '') for f in os.listdir('swc_data') if f.endswith('.swc'))
    df['root_id_str'] = df['root_id'].astype(str)
    df = df[df['root_id_str'].isin(existing)].copy()
    print(f"Loaded {len(df)} samples across {df['type'].nunique()} classes\n")

    # Fixed test set (10%), stratified
    class_counts = df['type'].value_counts()
    valid_classes = class_counts[class_counts >= 3].index
    df_valid = df[df['type'].isin(valid_classes)].copy()
    df_rare  = df[~df['type'].isin(valid_classes)].copy()

    dev_df, test_df = train_test_split(df_valid, test_size=0.1, stratify=df_valid['type'], random_state=42)
    dev_df = pd.concat([dev_df, df_rare]).sample(frac=1.0, random_state=42).reset_index(drop=True)

    print(f"Dev set:  {len(dev_df)} samples")
    print(f"Test set: {len(test_df)} samples (held out)\n")

    # Global label mapping (consistent across all folds)
    unique_labels = sorted(df['type'].unique())
    label_to_idx  = {label: i for i, label in enumerate(unique_labels)}
    idx_to_label  = {i: label for label, i in label_to_idx.items()}
    label_names   = [idx_to_label[i] for i in range(len(unique_labels))]

    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    fold_metrics = []
    all_results  = {'run_id': RUN_ID, 'k': k, 'epochs': epochs, 'folds': []}
    best_model_state = None
    best_overall_f1  = 0.0

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(dev_df, dev_df['type'])):
        print(f"\n{'='*60}")
        print(f"FOLD {fold_idx + 1}/{k}")
        print(f"{'='*60}")
        train_df = dev_df.iloc[train_idx].copy()
        val_df   = dev_df.iloc[val_idx].copy()
        print(f"Train: {len(train_df)}  |  Val: {len(val_df)}\n")

        model, preds, targets, probs, history = train_one_fold(
            train_df, val_df, label_to_idx, device, epochs=epochs, batch_size=batch_size
        )

        metrics = compute_metrics(targets, preds, probs, label_names)
        fold_metrics.append(metrics)

        print(f"\n--- Fold {fold_idx + 1} Results ---")
        print(f"  Accuracy:          {metrics['accuracy']:.4f}")
        print(f"  Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
        print(f"  Macro F1:          {metrics['macro_f1']:.4f}")
        print(f"  Weighted F1:       {metrics['weighted_f1']:.4f}")
        print(f"  AUC-ROC (macro):   {metrics['auc_roc']:.4f}")

        if metrics['macro_f1'] > best_overall_f1:
            best_overall_f1  = metrics['macro_f1']
            best_model_state = {k_: v.cpu().clone() for k_, v in model.state_dict().items()}

        ckpt_path = os.path.join(LOG_DIR, f'fold_{fold_idx+1}_model.pth')
        torch.save({'model_state': model.state_dict(), 'label_to_idx': label_to_idx,
                    'metrics': metrics}, ckpt_path)

        all_results['folds'].append({'fold': fold_idx + 1, 'metrics': {
            k_: v for k_, v in metrics.items() if k_ not in ('per_class', 'confusion_matrix')
        }, 'history': history})

    # Cross-fold summary
    print(f"\n{'='*60}")
    print("CROSS-FOLD SUMMARY")
    print(f"{'='*60}")
    for metric in ('accuracy', 'balanced_accuracy', 'macro_f1', 'weighted_f1', 'auc_roc'):
        vals = [m[metric] for m in fold_metrics]
        print(f"  {metric:22s}: {np.mean(vals):.4f} ± {np.std(vals):.4f}  (min: {np.min(vals):.4f}, max: {np.max(vals):.4f})")

    # Test set evaluation with best fold model
    print(f"\n{'='*60}")
    print("FINAL TEST SET EVALUATION (best fold model)")
    print(f"{'='*60}")
    best_model = Neuron3DCNN(num_classes=len(unique_labels)).to(device)
    best_model.load_state_dict({k_: v.to(device) for k_, v in best_model_state.items()})
    best_model.eval()

    test_dataset = NeuronDataset(test_df, swc_dir='swc_data', augment=False)
    test_dataset.label_to_idx = label_to_idx
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    test_preds, test_targets, test_probs = [], [], []
    with torch.no_grad():
        for data, pos, target in tqdm(test_loader, desc="Test Evaluation"):
            data, pos, target = data.to(device), pos.to(device), target.to(device)
            output = best_model(data, pos)
            probs  = torch.softmax(output, dim=1)
            _, p   = torch.max(output, 1)
            test_preds.extend(p.cpu().numpy())
            test_targets.extend(target.cpu().numpy())
            test_probs.extend(probs.cpu().numpy())

    test_metrics = compute_metrics(np.array(test_targets), np.array(test_preds),
                                   np.array(test_probs), label_names)

    print(f"  Accuracy:          {test_metrics['accuracy']:.4f}")
    print(f"  Balanced Accuracy: {test_metrics['balanced_accuracy']:.4f}")
    print(f"  Macro F1:          {test_metrics['macro_f1']:.4f}")
    print(f"  Weighted F1:       {test_metrics['weighted_f1']:.4f}")
    print(f"  AUC-ROC (macro):   {test_metrics['auc_roc']:.4f}")
    print(f"\nPer-class report:")
    print(classification_report(test_targets, test_preds, target_names=label_names, zero_division=0))

    all_results['cv_summary'] = {
        metric: {'mean': float(np.mean([m[metric] for m in fold_metrics])),
                 'std':  float(np.std( [m[metric] for m in fold_metrics]))}
        for metric in ('accuracy', 'balanced_accuracy', 'macro_f1', 'weighted_f1', 'auc_roc')
    }
    all_results['test_metrics'] = test_metrics

    with open(LOG_JSON, 'w') as f:
        json.dump(all_results, f, indent=2)

    torch.save({'model_state': best_model_state, 'label_to_idx': label_to_idx,
                'test_metrics': test_metrics},
               os.path.join(LOG_DIR, 'best_kfold_model.pth'))

    print(f"\nAll results saved to {LOG_DIR}")
    print(f"Text log:  {LOG_TXT}")
    print(f"JSON log:  {LOG_JSON}")


if __name__ == '__main__':
    run_kfold(k=5, epochs=20, batch_size=16)
