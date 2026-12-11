import torch
import torch.nn as nn
import torch.nn.functional as F


class RRDB(nn.Module):
    def __init__(self, ch=64):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(ch, ch, 3, 1, 1),
        )

    def forward(self, x):
        return x + 0.2 * self.block(x)


class Generator(nn.Module):
    def __init__(self, in_channels=2, out_channels=2, nf=64, nb=8):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, nf, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(nf) for _ in range(nb)])
        self.conv2 = nn.Conv2d(nf, nf, 3, 1, 1)

        self.up1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.up2 = nn.Conv2d(nf, nf, 3, 1, 1)

        self.conv3 = nn.Conv2d(nf, out_channels, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2)

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(self.body(x1))
        feat = x1 + x2

        feat = self.lrelu(F.interpolate(feat, scale_factor=2, mode="nearest"))
        feat = self.lrelu(self.up1(feat))

        feat = self.lrelu(F.interpolate(feat, scale_factor=2, mode="nearest"))
        feat = self.lrelu(self.up2(feat))

        return self.conv3(feat)


class Discriminator(nn.Module):
    def __init__(self, in_channels=2):
        super().__init__()

        def block(i, o, s):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, s, 1),
                nn.InstanceNorm2d(o),
                nn.LeakyReLU(0.2),
            )

        self.net = nn.Sequential(
            block(in_channels, 64, 1),
            block(64, 64, 2),
            block(64, 128, 1),
            block(128, 128, 2),
            block(128, 256, 1),
            block(256, 256, 2),
            nn.Conv2d(256, 1, 3, 1, 1),
        )

    def forward(self, x):
        return self.net(x)