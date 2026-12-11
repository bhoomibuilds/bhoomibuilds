import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, channels=64):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.PReLU(),

            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return x + self.block(x)


class SatSuRE(nn.Module):
    """
    SatSuRE
    Satellite Super-Resolution Engine

    Oceanographic Super-Resolution Network

    Input :
        (B,1,H,W)

    Output :
        (B,1,4H,4W)
    """

    def __init__(
        self,
        in_channels=1,
        out_channels=1,
        num_features=64,
        num_blocks=16,
        upscale_factor=4,
    ):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            num_features,
            kernel_size=9,
            padding=4,
        )

        self.residual_blocks = nn.Sequential(
            *[
                ResidualBlock(num_features)
                for _ in range(num_blocks)
            ]
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(
                num_features,
                num_features,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm2d(num_features),
        )

        upsampling = []

        for _ in range(int(upscale_factor).bit_length() - 1):
            upsampling.extend([
                nn.Conv2d(
                    num_features,
                    num_features * 4,
                    kernel_size=3,
                    padding=1,
                ),
                nn.PixelShuffle(2),
                nn.PReLU(),
            ])

        self.upsample = nn.Sequential(*upsampling)

        self.conv3 = nn.Conv2d(
            num_features,
            out_channels,
            kernel_size=9,
            padding=4,
        )

        self._initialize_weights()

    ########################################################

    def forward(self, x):

        x1 = self.conv1(x)

        x = self.residual_blocks(x1)

        x = self.conv2(x)

        x = x + x1

        x = self.upsample(x)

        x = self.conv3(x)

        return x

    ########################################################

    def _initialize_weights(self):

        for m in self.modules():

            if isinstance(m, nn.Conv2d):

                nn.init.kaiming_normal_(
                    m.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )

                if m.bias is not None:
                    nn.init.zeros_(m.bias)

            elif isinstance(m, nn.BatchNorm2d):

                nn.init.ones_(m.weight)

                nn.init.zeros_(m.bias)