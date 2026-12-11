import torch
import torch.nn as nn


class SinSR_Model(nn.Module):
    def __init__(self, in_channels=2, out_channels=2, nf=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, nf, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(nf, nf, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(nf, nf, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(nf, out_channels, 3, 1, 1),
        )

    def forward(self, x, noise):
        x = x + noise
        return self.net(x)