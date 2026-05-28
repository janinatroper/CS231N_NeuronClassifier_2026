"""
Quick baseline: trains on 2000 samples for 20 epochs with NO position feature.
Used to compare against train_quick_test.py (with position).
"""
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from preprocessing import preprocess_neuron

EPOCHS = 20
BATCH_SIZE = 64
SUBSET_SIZE = 2000
PLOT_PATH = 'quick_baseline_curves.png'

class NeuronDatasetNoPos(Dataset):
    def __init__(self, df, swc_dir="swc_data", augment=False):
        self.df = df
        self.swc_dir = swc_dir
        self.augment = augment
        self.label_to_idx = {}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        try:
            row = self.df.iloc[idx]
            swc_path = os.path.join(self.swc_dir, f"{row['root_id']}.swc")
            voxels = preprocess_neuron(swc_path)
            if self.augment:
                for axis in range(3):
                    if np.random.rand() > 0.5:
                        voxels = np.flip(voxels, axis=axis).copy()
            tensor_data  = torch.tensor(voxels).unsqueeze(0)
            tensor_label = torch.tensor(self.label_to_idx[row['type']], dtype=torch.long)
            return tensor_data, tensor_label
        except Exception as e:
            return self.__getitem__((idx + 1) % len(self))

class Neuron3DCNNNoPos(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv1   = nn.Conv3d(1,   16, 3, padding=1)
        self.bn1     = nn.BatchNorm3d(16)
        self.stride1 = nn.Conv3d(16,  16, 3, stride=2, padding=1)
        self.conv2   = nn.Conv3d(16,  32, 3, padding=1)
        self.bn2     = nn.BatchNorm3d(32)
        self.stride2 = nn.Conv3d(32,  32, 3, stride=2, padding=1)
        self.conv3   = nn.Conv3d(32,  64, 3, padding=1)
        self.bn3     = nn.BatchNorm3d(64)
        self.stride3 = nn.Conv3d(64,  64, 3, stride=2, padding=1)
        self.conv4   = nn.Conv3d(64, 128, 3, padding=1)
        self.bn4     = nn.BatchNorm3d(128)
        self.stride4 = nn.Conv3d(128,128, 3, stride=2, padding=1)
        self.gap     = nn.AdaptiveAvgPool3d(1)
        self.drop1   = nn.Dropout(0.5)
        self.fc1     = nn.Linear(128, 256)
        self.drop2   = nn.Dropout(0.3)
        self.fc2     = nn.Linear(256, num_classes)

    def forward(self, x):
        import torch.nn.functional as F
        x = self.stride1(F.relu(self.bn1(self.conv1(x))))
        x = self.stride2(F.relu(self.bn2(self.conv2(x))))
        x = self.stride3(F.relu(self.bn3(self.conv3(x))))
        x = self.stride4(F.relu(self.bn4(self.conv4(x))))
        x = self.gap(x).view(x.size(0), -1)
        x = self.drop1(x)
        x = F.relu(self.fc1(x))
        x = self.drop2(x)
        return self.fc2(x)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

df = pd.read_csv('filtered_visual_neuron_types.csv')
df['type'] = df['type'].astype(str).str.strip()
existing = set(f.replace('.swc', '') for f in os.listdir('swc_data') if f.endswith('.swc'))
df['root_id_str'] = df['root_id'].astype(str)
df = df[df['root_id_str'].isin(existing)].copy()

class_counts = df['type'].value_counts()
valid_classes = class_counts[class_counts >= 3].index
df = df[df['type'].isin(valid_classes)].copy()
_, df_subset = train_test_split(df, test_size=SUBSET_SIZE/len(df),
                                stratify=df['type'], random_state=42)
df_subset = df_subset.reset_index(drop=True)
print(f"Subset: {len(df_subset)} samples, {df_subset['type'].nunique()} classes")

train_df, val_df = train_test_split(df_subset, test_size=0.2,
                                    stratify=df_subset['type'], random_state=42)
train_df = train_df.reset_index(drop=True)
val_df   = val_df.reset_index(drop=True)

unique_labels = sorted(df['type'].unique())
label_to_idx  = {label: i for i, label in enumerate(unique_labels)}
num_classes   = len(unique_labels)

train_dataset = NeuronDatasetNoPos(train_df, augment=True)
val_dataset   = NeuronDatasetNoPos(val_df,   augment=False)
train_dataset.label_to_idx = label_to_idx
val_dataset.label_to_idx   = label_to_idx

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=1)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=1)

model     = Neuron3DCNNNoPos(num_classes=num_classes).to(device)
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = optim.AdamW(model.parameters(), lr=0.0003, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

train_accs, val_accs, train_f1s, val_f1s = [], [], [], []

for epoch in range(1, EPOCHS + 1):
    model.train()
    all_preds, all_targets = [], []
    for data, target in tqdm(train_loader, desc=f"Epoch {epoch} Train", leave=False):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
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
        for data, target in tqdm(val_loader, desc=f"Epoch {epoch} Val", leave=False):
            data, target = data.to(device), target.to(device)
            output = model(data)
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

epochs = list(range(1, EPOCHS + 1))
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle(f'Baseline — {SUBSET_SIZE} samples, NO position', fontweight='bold')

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
print(f"\nSaved to {PLOT_PATH}")
print(f"Final Val Acc: {val_accs[-1]:.4f} | Final Val F1: {val_f1s[-1]:.4f}")
