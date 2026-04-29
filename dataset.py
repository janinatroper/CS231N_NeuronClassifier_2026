import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import os
import numpy as np
from preprocessing import preprocess_neuron
from sklearn.model_selection import train_test_split
from collections import Counter

class NeuronDataset(Dataset):
    def __init__(self, df, swc_dir="swc_data", grid_size=64, augment=False):
        self.df = df
        self.swc_dir = swc_dir
        self.grid_size = grid_size
        self.augment = augment
        
        unique_labels = sorted(self.df['type'].unique())
        self.label_to_idx = {label: i for i, label in enumerate(unique_labels)}
        self.idx_to_label = {i: label for label, i in self.label_to_idx.items()}
        
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, idx):
        try:
            row = self.df.iloc[idx]
            root_id = row['root_id']
            label_str = row['type']
            
            swc_path = os.path.join(self.swc_dir, f"{root_id}.swc")
            
            # Preprocess on the fly 
            voxels = preprocess_neuron(swc_path, grid_size=self.grid_size)
            
            if self.augment:
                # Basic 3D rotations by swapping axes
                axes = [0, 1, 2]
                np.random.shuffle(axes)
                voxels = np.transpose(voxels, axes)
                
                # Simple flips
                for axis in range(3):
                    if np.random.rand() > 0.5:
                        voxels = np.flip(voxels, axis=axis).copy()
            
            tensor_data = torch.tensor(voxels).unsqueeze(0) # Output shape: (1, 64, 64, 64)
            tensor_label = torch.tensor(self.label_to_idx[label_str], dtype=torch.long)
            
            return tensor_data, tensor_label
        except Exception as e:
            print(f"[WARN] Skipping bad sample {idx}: {e}")
            # Safely skip to the next sample to prevent training on blank grids
            return self.__getitem__((idx + 1) % len(self))

def prepare_data(csv_path="filtered_visual_neuron_types.csv", batch_size=8, swc_dir="swc_data"):
    df = pd.read_csv(csv_path)
    df['type'] = df['type'].astype(str).str.strip()
    
    print("Checking for existing SWC files...")
    import glob
    existing_files = set([os.path.basename(f).replace('.swc', '') for f in glob.glob(os.path.join(swc_dir, '*.swc'))])
    df['root_id_str'] = df['root_id'].astype(str)
    
    original_len = len(df)
    df = df[df['root_id_str'].isin(existing_files)].copy()
    print(f"Kept {len(df)} out of {original_len} rows matching SWC files.")
    
    # We must cleanly separate classes with < 3 examples so stratified train/test split doesn't crash mathematically
    class_counts = df['type'].value_counts()
    valid_classes = class_counts[class_counts >= 3].index
    
    df_valid = df[df['type'].isin(valid_classes)].copy()
    df_rare = df[~df['type'].isin(valid_classes)].copy()
    
    print(f"Skipping strict stratification for {len(df_rare)} samples belonging to ultra-rare classes. Placing them permanently in training set.")
    
    # ~80/10/10 Split configuration
    train_valid, test_df = train_test_split(df_valid, test_size=0.1, stratify=df_valid['type'], random_state=42)
    train_df, val_df = train_test_split(train_valid, test_size=0.1111, stratify=train_valid['type'], random_state=42)
    
    # Re-inject ultra rare samples strictly to Training set so the model at least discovers they exist
    train_df = pd.concat([train_df, df_rare]).sample(frac=1.0, random_state=42).reset_index(drop=True)
    
    print(f"Train size: {len(train_df)}, Val size: {len(val_df)}, Test size: {len(test_df)}")
    
    # Calculate inverse frequency class weights to stabilize the CrossEntropyLoss
    total_samples = len(train_df)
    counts = train_df['type'].value_counts().to_dict()
    unique_labels = sorted(df['type'].unique())
    weights = []
    
    for label in unique_labels:
        count = counts.get(label, 0)
        if count == 0:
            weights.append(1.0) # Standard fallback weight
        else:
            weights.append(total_samples / (len(unique_labels) * count))
            
    weights_tensor = torch.tensor(weights, dtype=torch.float32)

    train_dataset = NeuronDataset(train_df, swc_dir=swc_dir, augment=True)
    val_dataset = NeuronDataset(val_df, swc_dir=swc_dir, augment=False)
    test_dataset = NeuronDataset(test_df, swc_dir=swc_dir, augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    return train_loader, val_loader, test_loader, weights_tensor, len(unique_labels)

if __name__ == "__main__":
    train_load, val_load, test_load, w, c = prepare_data(batch_size=2)
    print(f"Num classes found: {c}, Weights tensor size: {w.shape}")
    for batch_x, batch_y in train_load:
        print(f"First Batch X shape (data): {batch_x.shape}")
        print(f"First Batch Y shape (labels): {batch_y.shape}")
        break
