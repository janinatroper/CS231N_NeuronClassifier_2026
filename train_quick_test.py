"""
Quick test script: trains on a small subset (2000 samples) for 20 epochs
and plots train vs val accuracy to validate position feature.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import DataLoader

from dataset import NeuronDataset
from model import Neuron3DCNN

EPOCHS = 20
BATCH_SIZE = 64
SUBSET_SIZE = 2000
PLOT_PATH = 'quick_test_curves.png'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# Load and filter data
df = pd.read_csv('filtered_visual_neuron_types.csv')
df['type'] = df['type'].astype(str).str.strip()
existing = set(f.replace('.swc', '') for f in os.listdir('swc_data') if f.endswith('.swc'))
df['root_id_str'] = df['root_id'].astype(str)
df = df[df['root_id_str'].isin(existing)].copy()

# Take a stratified subset
class_counts = df['type'].value_counts()
valid_classes = class_counts[class_counts >= 3].index
df = df[df['type'].isin(valid_classes)].copy()
_, df_subset = train_test_split(df, test_size=SUBSET_SIZE/len(df),
                                 stratify=df['type'], random_state=42)
df_subset = df_subset.reset_index(drop=True)
print(f"Subset size: {len(df_subset)} samples, {df_subset['type'].nunique()} classes")

train_df, val_df = train_test_split(df_subset, test_size=0.2,
                                     stratify=df_subset['type'], random_state=42)
train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)

unique_labels = sorted(df['type'].unique())
label_to_idx = {label: i for i, label in enumerate(unique_labels)}
num_classes = len(unique_labels)

train_dataset = NeuronDataset(train_df, swc_dir='swc_data', augment=True)
val_dataset   = NeuronDataset(val_df,   swc_dir='swc_data', augment=False)
train_dataset.label_to_idx = label_to_idx
val_dataset.label_to_idx   = label_to_idx

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=1)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=1)

model     = Neuron3DCNN(num_classes=num_classes).to(device)
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = optim.AdamW(model.parameters(), lr=0.0003, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

train_accs, val_accs, train_f1s, val_f1s = [], [], [], []

for epoch in range(1, EPOCHS + 1):
    model.train()
    all_preds, all_targets = [], []
    for data, pos, target in tqdm(train_loader, desc=f"Epoch {epoch} Train", leave=False):
        data, pos, target = data.to(device), pos.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data, pos)
        loss = criterion(output, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        _, preds = torch.max(output, 1)
        all_preds.extend(preds.cpu().numpy())
        all_targets.extend(target.cpu().numpy())

    train_acc = accuracy_score(all_targets, all_preds)
    train_f1  = f1_score(all_targets, all_preds, average='macro', zero_division=0)

    model.eval()
    val_preds, val_targets = [], []
    with torch.no_grad():
        for data, pos, target in tqdm(val_loader, desc=f"Epoch {epoch} Val", leave=False):
            data, pos, target = data.to(device), pos.to(device), target.to(device)
            output = model(data, pos)
            _, preds = torch.max(output, 1)
            val_preds.extend(preds.cpu().numpy())
            val_targets.extend(target.cpu().numpy())

    val_acc = accuracy_score(val_targets, val_preds)
    val_f1  = f1_score(val_targets, val_preds, average='macro', zero_division=0)

    train_accs.append(train_acc)
    val_accs.append(val_acc)
    train_f1s.append(train_f1)
    val_f1s.append(val_f1)

    print(f"Epoch {epoch:02d} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | Train F1: {train_f1:.4f} | Val F1: {val_f1:.4f}")
    scheduler.step()

# Plot
epochs = list(range(1, EPOCHS + 1))
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle(f'Quick Test — {SUBSET_SIZE} samples, position + midline reflection', fontweight='bold')

axes[0].plot(epochs, train_accs, label='Train', color='steelblue', marker='o', markersize=3)
axes[0].plot(epochs, val_accs,   label='Val',   color='tomato',    marker='o', markersize=3)
axes[0].set_title('Accuracy')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].set_ylim(0, 1)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(epochs, train_f1s, label='Train', color='steelblue', marker='o', markersize=3)
axes[1].plot(epochs, val_f1s,   label='Val',   color='tomato',    marker='o', markersize=3)
axes[1].set_title('Macro F1')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('F1')
axes[1].set_ylim(0, 1)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(PLOT_PATH, dpi=150, bbox_inches='tight')
print(f"\nSaved plot to {PLOT_PATH}")
print(f"Final Val Acc: {val_accs[-1]:.4f} | Final Val F1: {val_f1s[-1]:.4f}")
