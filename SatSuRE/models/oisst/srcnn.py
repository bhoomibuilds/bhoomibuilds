import torch
import torch.nn as nn


class SRCNN(nn.Module):
    """
    Super-Resolution Convolutional Neural Network (SRCNN)

    Input :
        (B, 1, H, W)

    Output:
        (B, 1, 4H, 4W)

    Note:
        Input should already be bicubic upsampled to the target size.
    """

    def __init__(
        self,
        in_channels=1,
        out_channels=1,
        features=(64, 32)
    ):
        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(
                in_channels,
                features[0],
                kernel_size=9,
                padding=4
            ),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                features[0],
                features[1],
                kernel_size=5,
                padding=2
            ),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                features[1],
                out_channels,
                kernel_size=5,
                padding=2
            )
        )

        self._initialize_weights()

    ############################################################

    def forward(self, x):

        return self.features(x)

    ############################################################

    def _initialize_weights(self):

        for m in self.modules():

            if isinstance(m, nn.Conv2d):

                nn.init.kaiming_normal_(
                    m.weight,
                    mode="fan_out",
                    nonlinearity="relu"
                )

                if m.bias is not None:
                    nn.init.zeros_(m.bias)