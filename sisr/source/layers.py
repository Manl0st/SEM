import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, n_channels: int, bm=True, res_scale=1):
        super().__init__()

        self.res_scale = res_scale

        self.bm1 = nn.BatchNorm2d(n_channels) if bm else None
        self.bm2 = nn.BatchNorm2d(n_channels) if bm else None
        self.relu = nn.ReLU()

        bias = True if bm else False

        self.conv1 = nn.Conv2d(n_channels, n_channels, 3, padding="same", bias=bias)
        self.conv2 = nn.Conv2d(n_channels, n_channels, 3, padding="same", bias=bias)

    def forward(self, x):
        out = self.conv1(x)
        if self.bm1:
            out = self.bm1(out)
        out = self.relu(out)
        out = self.conv2(out)
        if self.bm2:
            out = self.bm2(out)
        out = out + x * self.res_scale

        return out
