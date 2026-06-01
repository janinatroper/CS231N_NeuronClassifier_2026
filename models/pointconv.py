"""
PointConv classifier for neuron skeleton classification.

Architecture:
  3 × Set Abstraction (FPS → ball query → density-weighted MLP conv → pool)
  Global feature (max + avg pool)
  FC classifier

Input: (B, N, 3) point cloud in normalized coords [-1, 1].
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Geometry utilities
# ---------------------------------------------------------------------------

def farthest_point_sample(xyz: torch.Tensor, n_sample: int) -> torch.Tensor:
    """Iterative farthest-point sampling. Returns (B, n_sample) indices."""
    B, N, _ = xyz.shape
    device = xyz.device
    idx = torch.zeros(B, n_sample, dtype=torch.long, device=device)
    dist = torch.full((B, N), float("inf"), device=device)
    farthest = torch.randint(0, N, (B,), device=device)
    for i in range(n_sample):
        idx[:, i] = farthest
        center = xyz[torch.arange(B, device=device), farthest].unsqueeze(1)  # (B,1,3)
        d = ((xyz - center) ** 2).sum(-1)                                     # (B,N)
        dist = torch.min(dist, d)
        farthest = dist.argmax(-1)
    return idx


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """
    points : (B, N, C)
    idx    : (B, ...) long
    returns: (B, ..., C)
    """
    B = points.shape[0]
    view = [B] + [1] * (idx.dim() - 1)
    expand = [-1] + list(idx.shape[1:])
    batch_idx = torch.arange(B, device=points.device).view(view).expand(expand)
    return points[batch_idx, idx]


def ball_query(
    xyz: torch.Tensor,
    new_xyz: torch.Tensor,
    radius: float,
    k: int,
) -> torch.Tensor:
    """
    xyz     : (B, N, 3) — all points
    new_xyz : (B, M, 3) — centroids
    Returns : (B, M, K) indices; points outside the ball are padded with
              the first valid neighbor's index.
    """
    diff = new_xyz.unsqueeze(2) - xyz.unsqueeze(1)   # (B, M, N, 3)
    dist2 = (diff ** 2).sum(-1)                       # (B, M, N)
    sorted_dist, sorted_idx = dist2.sort(dim=-1)
    idx = sorted_idx[:, :, :k]                        # (B, M, K)
    mask = sorted_dist[:, :, :k] > radius ** 2
    idx[mask] = idx[:, :, :1].expand_as(idx)[mask]
    return idx


# ---------------------------------------------------------------------------
# PointConv Set Abstraction layer
# ---------------------------------------------------------------------------

def _mlp_block(in_ch: int, channels: list[int]):
    """Shared linear MLP with BN + ReLU operating on flattened (N, C) input."""
    layers = []
    for ch in channels:
        layers += [nn.Linear(in_ch, ch), nn.BatchNorm1d(ch), nn.ReLU(inplace=True)]
        in_ch = ch
    return nn.Sequential(*layers), in_ch


class PointConvSA(nn.Module):
    """
    Set Abstraction with Gaussian distance-weighted convolution.

    Samples n_sample centroids via FPS, groups k neighbours within radius,
    applies a shared MLP to (relative_xyz ‖ feature), then aggregates with
    distance-weighted sum (closer neighbours contribute more).
    """

    def __init__(
        self,
        n_sample: int,
        radius: float,
        k: int,
        in_ch: int,
        mlp_chs: list[int],
    ):
        super().__init__()
        self.n_sample = n_sample
        self.radius = radius
        self.k = k
        self.mlp, self.out_ch = _mlp_block(3 + in_ch, mlp_chs)

    def forward(self, xyz: torch.Tensor, feats: torch.Tensor | None = None):
        """
        xyz   : (B, N, 3)
        feats : (B, N, in_ch) or None
        Returns new_xyz (B, M, 3), new_feats (B, M, out_ch)
        """
        B, N, _ = xyz.shape
        M, K = self.n_sample, self.k

        fps_idx = farthest_point_sample(xyz, M)           # (B, M)
        new_xyz = index_points(xyz, fps_idx)              # (B, M, 3)

        ball_idx = ball_query(xyz, new_xyz, self.radius, K)   # (B, M, K)
        grp_xyz = index_points(xyz, ball_idx)             # (B, M, K, 3)
        grp_xyz = grp_xyz - new_xyz.unsqueeze(2)          # relative coords

        if feats is not None:
            grp_f = index_points(feats, ball_idx)         # (B, M, K, in_ch)
            grp = torch.cat([grp_xyz, grp_f], dim=-1)    # (B, M, K, 3+in_ch)
        else:
            grp = grp_xyz                                 # (B, M, K, 3)

        C = grp.shape[-1]

        # Gaussian distance weight (normalised over neighborhood)
        dist2 = (grp_xyz ** 2).sum(-1, keepdim=True)     # (B, M, K, 1)
        w = torch.exp(-dist2 / (self.radius ** 2 + 1e-8))
        w = w / (w.sum(dim=2, keepdim=True) + 1e-8)      # sums to 1 over K

        # Shared MLP on flattened neighbourhood
        out = self.mlp(grp.reshape(B * M * K, C))        # (B*M*K, out_ch)
        out = out.reshape(B, M, K, self.out_ch)

        # Distance-weighted aggregation
        out = (out * w).sum(dim=2)                        # (B, M, out_ch)

        return new_xyz, out


# ---------------------------------------------------------------------------
# Full classifier
# ---------------------------------------------------------------------------

class PointConvClassifier(nn.Module):
    """
    3-level PointConv for neuron type classification.

    n_points : expected number of input points (1024 default)
    dropout  : dropout probability in the FC head
    """

    def __init__(self, num_classes: int, n_points: int = 1024, dropout: float = 0.4, pos_dim: int = 6):
        super().__init__()
        self.pos_dim = pos_dim

        # Radii are in normalised coords (point cloud scaled to [-1, 1]).
        self.sa1 = PointConvSA(n_sample=512, radius=0.10, k=32,  in_ch=0,   mlp_chs=[32, 32, 64])
        self.sa2 = PointConvSA(n_sample=128, radius=0.20, k=64,  in_ch=64,  mlp_chs=[64, 64, 128])
        self.sa3 = PointConvSA(n_sample=32,  radius=0.40, k=128, in_ch=128, mlp_chs=[128, 128, 256])

        # Global feature: MLP → max + avg pool
        self.global_mlp, g_ch = _mlp_block(256 + 3, [256, 512])
        global_feat_dim = g_ch * 2 + pos_dim   # max ‖ avg ‖ synapse position

        self.classifier = nn.Sequential(
            nn.Linear(global_feat_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(256, num_classes),
        )

    def forward(self, xyz: torch.Tensor, pos: torch.Tensor = None) -> torch.Tensor:
        """
        xyz : (B, N, 3), values in [-1, 1]
        pos : (B, 6) normalized synapse position vector, or None → zeros
        Returns logits (B, num_classes)
        """
        xyz1, f1 = self.sa1(xyz)
        xyz2, f2 = self.sa2(xyz1, f1)
        xyz3, f3 = self.sa3(xyz2, f2)

        # Global context: concat xyz to features, run MLP, pool
        B, M, _ = xyz3.shape
        x = torch.cat([xyz3, f3], dim=-1)                 # (B, M, 3+256)
        x = self.global_mlp(x.reshape(B * M, -1)).reshape(B, M, -1)
        g = torch.cat([x.max(1).values, x.mean(1)], dim=-1)  # (B, 1024)

        if self.pos_dim > 0:
            if pos is None:
                pos = torch.zeros(B, self.pos_dim, device=xyz.device, dtype=xyz.dtype)
            g = torch.cat([g, pos], dim=-1)               # (B, 1024 + pos_dim)

        return self.classifier(g)


if __name__ == "__main__":
    model = PointConvClassifier(num_classes=64)
    dummy = torch.randn(2, 1024, 3)
    out = model(dummy)
    print(f"Output shape: {out.shape}")   # (2, 64)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")