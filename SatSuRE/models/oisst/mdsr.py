import torch
import torch.nn as nn
import torch.nn.functional as F


############################################################
# Residual Block
############################################################

class ResBlock(nn.Module):

    def __init__(self, channels=64, res_scale=0.1):
        super().__init__()

        self.res_scale = res_scale

        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x):

        res = self.body(x)

        return x + res * self.res_scale


############################################################
# Upsampler
############################################################

class Upsampler(nn.Module):

    def __init__(self,
                 scale,
                 channels):

        super().__init__()

        modules = []

        if scale == 4:

            for _ in range(2):

                modules += [

                    nn.Conv2d(
                        channels,
                        channels * 4,
                        kernel_size=3,
                        padding=1
                    ),

                    nn.PixelShuffle(2),

                    nn.ReLU(inplace=True)
                ]

        elif scale == 2:

            modules += [

                nn.Conv2d(
                    channels,
                    channels * 4,
                    kernel_size=3,
                    padding=1
                ),

                nn.PixelShuffle(2),

                nn.ReLU(inplace=True)
            ]

        else:

            raise ValueError("Supported scales are only 2 and 4.")

        self.body = nn.Sequential(*modules)

    def forward(self, x):

        return self.body(x)


############################################################
# MDSR
############################################################

class MDSR(nn.Module):

    def __init__(
            self,
            in_channels=1,
            out_channels=1,
            num_features=64,
            num_blocks=16,
            scale=4):

        super().__init__()

        ####################################################

        self.head = nn.Conv2d(
            in_channels,
            num_features,
            kernel_size=3,
            padding=1
        )

        ####################################################

        self.body = nn.Sequential(

            *[
                ResBlock(num_features)
                for _ in range(num_blocks)
            ]

        )

        ####################################################

        self.upsample = Upsampler(
            scale,
            num_features
        )

        ####################################################

        self.tail = nn.Conv2d(
            num_features,
            out_channels,
            kernel_size=3,
            padding=1
        )

        self.initialize_weights()

    ########################################################

    def forward(self, x):

        x = self.head(x)

        res = self.body(x)

        res = res + x

        res = self.upsample(res)

        out = self.tail(res)

        return out

    ########################################################

    def initialize_weights(self):

        for m in self.modules():

            if isinstance(m, nn.Conv2d):

                nn.init.kaiming_normal_(
                    m.weight,
                    mode="fan_out",
                    nonlinearity="relu"
                )

                if m.bias is not None:
                    nn.init.zeros_(m.bias)