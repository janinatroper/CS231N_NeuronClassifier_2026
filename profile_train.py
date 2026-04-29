import torch
import time
import os
import numpy as np
from torch.utils.data import DataLoader
from dataset import prepare_data
from model import Neuron3DCNN

def profile():
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # 1. Profile Model Execution
    model = Neuron3DCNN(num_classes=171).to(device)
    optimizer = torch.optim.Adam(model.parameters())
    criterion = torch.nn.CrossEntropyLoss()
    
    dummy_data = torch.randn(16, 1, 64, 64, 64).to(device)
    dummy_target = torch.randint(0, 171, (16,)).to(device)
    
    # Warmup
    for _ in range(3):
        out = model(dummy_data)
        loss = criterion(out, dummy_target)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    
    if device.type == 'mps': torch.mps.synchronize()
    
    start = time.time()
    n_batches = 10
    for _ in range(n_batches):
        out = model(dummy_data)
        loss = criterion(out, dummy_target)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    if device.type == 'mps': torch.mps.synchronize()
    end = time.time()
    gpu_time = (end - start) / n_batches
    print(f"Average GPU Batch Time (FW+BW): {gpu_time:.4f}s")

    # 2. Profile Data Loading (Single Threaded)
    train_loader, _, _, _, _ = prepare_data(batch_size=16)
    
    start = time.time()
    it = iter(train_loader)
    for _ in range(5):
        batch = next(it)
    end = time.time()
    io_time = (end - start) / 5
    print(f"Average Data Load Batch Time (with 2 workers): {io_time:.4f}s")

if __name__ == "__main__":
    profile()
