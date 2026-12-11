import torch
import torch.nn as nn
import torch.nn.functional as F

############################################################
# Residual Dense Block
############################################################

class ResidualDenseBlock(nn.Module):

    def __init__(self, channels=64, growth_channels=32):
        super().__init__()

        self.conv1 = nn.Conv2d(channels, growth_channels, 3, 1, 1)
        self.conv2 = nn.Conv2d(channels + growth_channels, growth_channels, 3, 1, 1)
        self.conv3 = nn.Conv2d(channels + growth_channels * 2, growth_channels, 3, 1, 1)
        self.conv4 = nn.Conv2d(channels + growth_channels * 3, growth_channels, 3, 1, 1)
        self.conv5 = nn.Conv2d(channels + growth_channels * 4, channels, 3, 1, 1)

        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):

        x1 = self.lrelu(self.conv1(x))

        x2 = self.lrelu(
            self.conv2(torch.cat([x, x1], dim=1))
        )

        x3 = self.lrelu(
            self.conv3(torch.cat([x, x1, x2], dim=1))
        )

        x4 = self.lrelu(
            self.conv4(torch.cat([x, x1, x2, x3], dim=1))
        )

        x5 = self.conv5(
            torch.cat([x, x1, x2, x3, x4], dim=1)
        )

        return x + 0.2 * x5


############################################################
# RRDB
############################################################

class RRDB(nn.Module):

    def __init__(self, channels=64):
        super().__init__()

        self.rdb1 = ResidualDenseBlock(channels)
        self.rdb2 = ResidualDenseBlock(channels)
        self.rdb3 = ResidualDenseBlock(channels)

    def forward(self, x):

        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)

        return x + 0.2 * out


############################################################
# RRDBNet Generator
############################################################

class RRDBNet(nn.Module):

    def __init__(
        self,
        in_channels=1,
        out_channels=1,
        num_features=64,
        num_blocks=10,
        upscale=4
    ):
        super().__init__()

        self.conv_first = nn.Conv2d(
            in_channels,
            num_features,
            3,
            1,
            1
        )

        self.trunk = nn.Sequential(
            *[
                RRDB(num_features)
                for _ in range(num_blocks)
            ]
        )

        self.trunk_conv = nn.Conv2d(
            num_features,
            num_features,
            3,
            1,
            1
        )

        up_layers = []

        for _ in range(upscale // 2):

            up_layers.extend([

                nn.Upsample(
                    scale_factor=2,
                    mode="nearest"
                ),

                nn.Conv2d(
                    num_features,
                    num_features,
                    3,
                    1,
                    1
                ),

                nn.LeakyReLU(
                    0.2,
                    inplace=True
                )
            ])

        self.upsampler = nn.Sequential(*up_layers)

        self.hr_conv = nn.Conv2d(
            num_features,
            num_features,
            3,
            1,
            1
        )

        self.last_conv = nn.Conv2d(
            num_features,
            out_channels,
            3,
            1,
            1
        )

        self.lrelu = nn.LeakyReLU(
            0.2,
            inplace=True
        )

    ########################################################

    def forward(self, x):

        feat = self.conv_first(x)

        trunk = self.trunk(feat)

        trunk = self.trunk_conv(trunk)

        feat = feat + trunk

        feat = self.upsampler(feat)

        feat = self.lrelu(
            self.hr_conv(feat)
        )

        out = self.last_conv(feat)

        return out


############################################################
# Discriminator
############################################################

class Discriminator(nn.Module):

    def __init__(self, in_channels=1):
        super().__init__()

        def block(in_c, out_c, stride):

            return nn.Sequential(

                nn.Conv2d(
                    in_c,
                    out_c,
                    3,
                    stride,
                    1
                ),

                nn.InstanceNorm2d(
                    out_c,
                    affine=True
                ),

                nn.LeakyReLU(
                    0.2,
                    inplace=True
                )
            )

        self.features = nn.Sequential(

            block(in_channels, 64, 1),
            block(64, 64, 2),

            block(64, 128, 1),
            block(128, 128, 2),

            block(128, 256, 1),
            block(256, 256, 2),

            nn.Conv2d(
                256,
                1,
                3,
                1,
                1
            )
        )

    ########################################################

    def forward(self, x):

        return self.features(x)