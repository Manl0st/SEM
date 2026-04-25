from typing import Literal

import source.layers as layers
import torch.nn as nn


class SRResNet(nn.Module):
    def __init__(
        self,
        n_channels: int,
        n_res_blocks: int,
        out: Literal["linear", "upsample"],
        bm=True,
        pool=True,
        dropout=False,
        res_scale=1,
        img_res=32,
    ):
        super().__init__()

        bias = True if bm else False

        self.bm = nn.BatchNorm2d(n_channels) if bm else None
        self.pool = nn.MaxPool2d(2) if pool else None
        self.scale_factor = 4 if pool else 2
        self.dropout = nn.Dropout() if dropout else None

        self.head = nn.Conv2d(3, n_channels, 3, padding="same", bias=bias)
        self.res_blocks = nn.Sequential(
            *[layers.ResBlock(n_channels, bm, res_scale) for _ in range(n_res_blocks)]
        )
        if out == "linear":
            self.last = nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(n_channels, img_res**2 * 3),
            )
        elif out == "upsample":
            self.last = nn.Sequential(
                nn.Upsample(scale_factor=self.scale_factor),
                nn.Conv2d(
                    n_channels, n_channels, kernel_size=3, padding="same", bias=bias
                ),
                nn.BatchNorm2d(n_channels),
                nn.ReLU(),
                nn.Conv2d(
                    n_channels, 3, kernel_size=3, padding="same", bias=bias
                ),
            )

    def forward(self, x):
        x = self.head(x)
        if self.bm:
            x = self.bm(x)
        if self.pool:
            x = self.pool(x)

        x = self.res_blocks(x)
        if self.dropout:
            x = self.dropout(x)
        x = self.last(x)

        return x
