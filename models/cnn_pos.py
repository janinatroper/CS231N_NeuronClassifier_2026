import torch
import torch.nn as nn
import torch.nn.functional as F


class Neuron3DCNN(nn.Module):
    def __init__(self, num_classes=38):
        super(Neuron3DCNN, self).__init__()

        # Input shape: (Batch, 1, 64, 64, 64)
        self.conv1   = nn.Conv3d(1,   16, kernel_size=3, padding=1)
        self.bn1     = nn.BatchNorm3d(16)
        self.stride1 = nn.Conv3d(16,  16, kernel_size=3, stride=2, padding=1)

        self.conv2   = nn.Conv3d(16,  32, kernel_size=3, padding=1)
        self.bn2     = nn.BatchNorm3d(32)
        self.stride2 = nn.Conv3d(32,  32, kernel_size=3, stride=2, padding=1)

        self.conv3   = nn.Conv3d(32,  64, kernel_size=3, padding=1)
        self.bn3     = nn.BatchNorm3d(64)
        self.stride3 = nn.Conv3d(64,  64, kernel_size=3, stride=2, padding=1)

        self.conv4   = nn.Conv3d(64, 128, kernel_size=3, padding=1)
        self.bn4     = nn.BatchNorm3d(128)
        self.stride4 = nn.Conv3d(128,128, kernel_size=3, stride=2, padding=1)

        self.gap = nn.AdaptiveAvgPool3d(1)  # → (batch, 128)

        # Position encoder: 6-dim (soma xyz + terminal xyz) → 32-dim
        # Gives position a fighting chance against 128 shape dims
        self.pos_embed = nn.Sequential(
            nn.Linear(6, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
        )

        # 128 shape + 32 position = 160
        self.drop1 = nn.Dropout(0.5)
        self.fc1   = nn.Linear(160, 256)
        self.drop2 = nn.Dropout(0.3)
        self.fc2   = nn.Linear(256, num_classes)

    def forward(self, x, pos):
        # Shape stream
        x = self.stride1(F.relu(self.bn1(self.conv1(x))))
        x = self.stride2(F.relu(self.bn2(self.conv2(x))))
        x = self.stride3(F.relu(self.bn3(self.conv3(x))))
        x = self.stride4(F.relu(self.bn4(self.conv4(x))))
        x = self.gap(x).view(x.size(0), -1)   # (batch, 128)

        # Position stream: project 6-dim → 32-dim
        pos_enc = self.pos_embed(pos)           # (batch, 32)

        # Fuse and classify
        x = torch.cat([x, pos_enc], dim=1)     # (batch, 160)
        x = self.drop1(x)
        x = F.relu(self.fc1(x))
        x = self.drop2(x)
        return self.fc2(x)


if __name__ == "__main__":
    model = Neuron3DCNN(num_classes=38)
    dummy_voxels = torch.randn(2, 1, 64, 64, 64)
    dummy_pos    = torch.randn(2, 6)   # soma(3) + terminal(3)
    out = model(dummy_voxels, dummy_pos)
    print("Output shape:", out.shape)  # (2, 38)
