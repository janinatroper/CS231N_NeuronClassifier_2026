import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import f1_score, balanced_accuracy_score
import numpy as np
from tqdm import tqdm
import os

import json

from dataset import prepare_data
from model import Neuron3DCNN

def train_model(epochs=10, batch_size=128, lr=0.0003):
    # Auto-detect Apple Silicon MPS or fallback to CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available() and torch.backends.mps.is_available():
        device = torch.device("mps")
        
    print(f"Using compute device: {device}")
    
    print("Preparing Datasets (This checks IDs and applies class weighting)...")
    train_loader, val_loader, test_loader, class_weights, num_classes = prepare_data(batch_size=batch_size)
    class_weights = torch.clamp(class_weights, max=5.0).to(device)
    
    print(f"Initializing 3D CNN Geometry for {num_classes} distinct neuron classifications...")
    model = Neuron3DCNN(num_classes=num_classes).to(device)
    
    # We pass the clamped frequency mapping directly into the loss function 
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    # Auto-resume from previous crash safely!
    checkpoint_path = 'best_neuron_3d_cnn.pth'
    log_path = 'training_log.json'
    best_f1 = 0.0
    start_epoch = 1
    history = []
    
    if os.path.exists(log_path):
        with open(log_path) as f:
            history = json.load(f)

    if os.path.exists(checkpoint_path):
        print(f"[*] Found existing checkpoint! Resuming training state from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if 'model_state' in checkpoint:
            model.load_state_dict(checkpoint['model_state'])
            optimizer.load_state_dict(checkpoint['optimizer_state'])
            scheduler.load_state_dict(checkpoint['scheduler_state'])
            best_f1 = checkpoint.get('best_f1', 0.0)
            start_epoch = checkpoint.get('epoch', 0) + 1
            print(f"[*] Successfully restored Optimizer arrays! Resuming from Epoch {start_epoch} with F1: {best_f1:.4f}")
        else:
            model.load_state_dict(checkpoint)
    
    print("Beginning full dataset training run on Apple Silicon MPS...")
    
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        running_loss = 0.0
        
        for batch_idx, (data, target) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch} Training")):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            running_loss += loss.item()
            
        print(f"Epoch {epoch} - Average Train Loss: {running_loss/len(train_loader):.4f}")
        
        # Validation Execution Layer
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_targets = []
        
        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(tqdm(val_loader, desc=f"Epoch {epoch} Validation")):
                data, target = data.to(device), target.to(device)
                output = model(data)
                loss = criterion(output, target)
                val_loss += loss.item()
                
                _, preds = torch.max(output, 1)
                val_preds.extend(preds.cpu().numpy())
                val_targets.extend(target.cpu().numpy())
                
        val_f1 = f1_score(val_targets, val_preds, average='macro', zero_division=0)
        val_bal_acc = balanced_accuracy_score(val_targets, val_preds)
        
        print(f"Epoch {epoch} - Average Val Loss: {val_loss/len(val_loader):.4f} | F1: {val_f1:.4f} | Balanced Acc: {val_bal_acc:.4f}")

        current_lr = scheduler.get_last_lr()[0]
        history.append({
            'epoch': epoch,
            'train_loss': running_loss / len(train_loader),
            'val_loss': val_loss / len(val_loader),
            'val_f1': val_f1,
            'val_bal_acc': val_bal_acc,
            'lr': current_lr
        })
        with open(log_path, 'w') as f:
            json.dump(history, f, indent=2)

        scheduler.step()
        
        # Checkpoint the best model with all execution states
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'scheduler_state': scheduler.state_dict(),
                'best_f1': best_f1
            }, checkpoint_path)
            print(f"[*] New best F1 score ({best_f1:.4f})! All arrays uniquely saved to '{checkpoint_path}'")
            
    print("\n[V] Full training cycle complete. Loading best checkpoint for test evaluation...")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    test_preds, test_targets = [], []
    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(tqdm(test_loader, desc="Test Set Evaluation")):
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, preds = torch.max(output, 1)
            test_preds.extend(preds.cpu().numpy())
            test_targets.extend(target.cpu().numpy())
            
    test_f1 = f1_score(test_targets, test_preds, average='macro', zero_division=0)
    test_bal_acc = balanced_accuracy_score(test_targets, test_preds)
    print(f"\nFinal Test F1: {test_f1:.4f} | Final Test Bal Acc: {test_bal_acc:.4f}")
    
if __name__ == "__main__":
    train_model(epochs=20, batch_size=16)
