import torch
import torch.nn as nn
import torch.nn.functional as F

class Neuron3DCNN(nn.Module):
    def __init__(self, num_classes=171):
        super(Neuron3DCNN, self).__init__()
        
        # Input shape expected: (Batch, 1 Channel, 64, 64, 64 voxels)
        self.conv1 = nn.Conv3d(1, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm3d(16)
        self.stride1 = nn.Conv3d(16, 16, kernel_size=3, stride=2, padding=1)
        
        self.conv2 = nn.Conv3d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm3d(32)
        self.stride2 = nn.Conv3d(32, 32, kernel_size=3, stride=2, padding=1)
        
        self.conv3 = nn.Conv3d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm3d(64)
        self.stride3 = nn.Conv3d(64, 64, kernel_size=3, stride=2, padding=1)
        
        self.conv4 = nn.Conv3d(64, 128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm3d(128)
        self.stride4 = nn.Conv3d(128, 128, kernel_size=3, stride=2, padding=1)
        
        self.gap = nn.AdaptiveAvgPool3d(1)

        # 128 from CNN + 3 position coordinates = 131
        self.drop1 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(131, 256)
        self.drop2 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x, pos):
        x = self.stride1(F.relu(self.bn1(self.conv1(x))))
        x = self.stride2(F.relu(self.bn2(self.conv2(x))))
        x = self.stride3(F.relu(self.bn3(self.conv3(x))))
        x = self.stride4(F.relu(self.bn4(self.conv4(x))))

        x = self.gap(x)
        x = x.view(x.size(0), -1)       # (batch, 128)
        x = torch.cat([x, pos], dim=1)  # (batch, 131)
        x = self.drop1(x)
        x = F.relu(self.fc1(x))
        x = self.drop2(x)
        x = self.fc2(x)
        return x

if __name__ == "__main__":
    model = Neuron3DCNN(num_classes=171)
    dummy_input = torch.randn(2, 1, 64, 64, 64)
    output = model(dummy_input)
    print("Output shape ensures we produce exactly:", output.shape)
