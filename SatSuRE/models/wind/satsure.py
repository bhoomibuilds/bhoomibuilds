import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.PReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return x + self.block(x)


class SatSuRE(nn.Module):
    def __init__(self, in_channels=2, out_channels=2):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 64, 9, padding=4)
        self.residual_blocks = nn.Sequential(*[ResidualBlock(64) for _ in range(16)])
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
        )
        self.upsample = nn.Sequential(
            nn.Conv2d(64, 256, 3, padding=1),
            nn.PixelShuffle(2),
            nn.PReLU(),
            nn.Conv2d(64, 256, 3, padding=1),
            nn.PixelShuffle(2),
            nn.PReLU(),
        )
        self.conv3 = nn.Conv2d(64, out_channels, 9, padding=4)

    def forward(self, x):
        x1 = self.conv1(x)
        x = self.residual_blocks(x1)
        x = self.conv2(x) + x1
        x = self.upsample(x)
        return self.conv3(x)