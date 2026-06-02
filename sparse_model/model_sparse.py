"""
model_sparse.py — Sparse 3D CNN for neuron morphology classification using SpConv.

Architecture:
  SubMConv3d blocks (preserve sparsity) + SparseConv3d strides (downsample)
  64³ → 32³ → 16³ → 8³ → dense → global avg pool → classifier head

Input:  spconv.SparseConvTensor  (binary occupancy, 1 feature channel)
Output: (B, num_classes) logits
"""

import torch
import torch.nn as nn
import spconv.pytorch as spconv


class SparseNeuronNet(nn.Module):
    def __init__(self, num_classes: int, grid_size: int = 64):
        super().__init__()
        self.grid_size = grid_size

        self.encoder = spconv.SparseSequential(

            # ── Block 1 — 64³, 1 → 32 channels ──────────────────────────────
            # SubMConv: compute only on occupied voxels, don't expand sparsity
            spconv.SubMConv3d(1, 32, 3, padding=1, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            spconv.SubMConv3d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            # Strided conv: spatially downsample 64 → 32
            spconv.SparseConv3d(32, 64, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),

            # ── Block 2 — 32³, 64 → 128 channels ────────────────────────────
            spconv.SubMConv3d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            spconv.SubMConv3d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            # Downsample 32 → 16
            spconv.SparseConv3d(64, 128, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),

            # ── Block 3 — 16³, 128 → 256 channels ───────────────────────────
            spconv.SubMConv3d(128, 128, 3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            spconv.SubMConv3d(128, 256, 3, padding=1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            # Downsample 16 → 8
            spconv.SparseConv3d(256, 256, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),

            # ── Block 4 — 8³, stay at 256 ────────────────────────────────────
            spconv.SubMConv3d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),

            # Convert sparse → dense (B, 256, 8, 8, 8)
            spconv.ToDense(),
        )

        # Global average pool → (B, 256)
        self.pool = nn.AdaptiveAvgPool3d(1)

        # Classifier head
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: spconv.SparseConvTensor) -> torch.Tensor:
        out = self.encoder(x)   # (B, 256, 8, 8, 8)
        out = self.pool(out)    # (B, 256, 1, 1, 1)
        return self.head(out)   # (B, num_classes)
