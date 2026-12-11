import torch
import torch.nn as nn


############################################################
# Residual Block
############################################################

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


############################################################
# Generator
############################################################

class Generator(nn.Module):

    def __init__(
        self,
        in_channels=1,
        out_channels=1,
        num_features=64,
        num_blocks=16,
        upscale_factor=4
    ):
        super().__init__()

        self.head = nn.Sequential(
            nn.Conv2d(in_channels, num_features, 9, padding=4),
            nn.PReLU()
        )

        self.body = nn.Sequential(
            *[ResidualBlock(num_features) for _ in range(num_blocks)]
        )

        self.body_conv = nn.Sequential(
            nn.Conv2d(num_features, num_features, 3, padding=1),
            nn.BatchNorm2d(num_features)
        )

        upsampling = []

        for _ in range(int(upscale_factor).bit_length() - 1):
            upsampling.extend([
                nn.Conv2d(num_features, num_features * 4, 3, padding=1),
                nn.PixelShuffle(2),
                nn.PReLU()
            ])

        self.upsample = nn.Sequential(*upsampling)

        self.tail = nn.Conv2d(
            num_features,
            out_channels,
            kernel_size=9,
            padding=4
        )

        self.initialize_weights()

    ########################################################

    def forward(self, x):

        x1 = self.head(x)

        x = self.body(x1)

        x = self.body_conv(x)

        x = x + x1

        x = self.upsample(x)

        x = self.tail(x)

        return x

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

            elif isinstance(m, nn.BatchNorm2d):

                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)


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
                    kernel_size=3,
                    stride=stride,
                    padding=1
                ),

                nn.BatchNorm2d(out_c),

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

            block(256, 512, 1),
            block(512, 512, 2),
        )

        self.pool = nn.AdaptiveAvgPool2d((6, 6))

        self.classifier = nn.Sequential(

            nn.Linear(512 * 6 * 6, 1024),

            nn.LeakyReLU(
                0.2,
                inplace=True
            ),

            nn.Linear(1024, 1)

        )

    ########################################################

    def forward(self, x):

        x = self.features(x)

        x = self.pool(x)

        x = torch.flatten(x, 1)

        x = self.classifier(x)

        return x