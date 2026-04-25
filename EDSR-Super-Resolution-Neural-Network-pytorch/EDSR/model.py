import layers
import torch.nn as nn


class SR_NN(nn.Module):
    def __init__(self, n_channels: int, n_res_blocks: int, res_scale: float = 0.1):
        super().__init__()

        self.head = nn.Conv2d(3, n_channels, 3, padding="same", bias=True)
        self.res_blocks = nn.Sequential(
            *[layers.ResBlock(n_channels, res_scale) for _ in range(n_res_blocks)]
        )
        self.res_conv = nn.Conv2d(n_channels, n_channels, 3, padding="same", bias=True)
        self.upsample = layers.Upsample(n_channels)
        self.tail = nn.Conv2d(n_channels, 3, 3, padding="same", bias=True)

    def forward(self, x):
        head_out = self.head(x)
        res_out = self.res_blocks(head_out)
        res_out = self.res_conv(res_out)
        res_out += head_out
        upsample_out = self.upsample(res_out)
        out = self.tail(upsample_out)

        return out
