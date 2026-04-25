import torch.nn as nn


def res_conv(n_channels):
    return nn.Conv2d(n_channels, n_channels, 3, padding="same", bias=True)


def upsample_conv(n_channels):
    return nn.Conv2d(n_channels, n_channels * 4, 3, padding="same", bias=True)


class ResBlock(nn.Module):
    def __init__(self, n_channels: int, res_scale: float):
        super().__init__()

        self.res_scale = res_scale

        self.conv1 = res_conv(n_channels)
        self.act = nn.ReLU()
        self.conv2 = res_conv(n_channels)

    def forward(self, x):
        out = self.conv1(x)
        out = self.act(out)
        out = self.conv2(out)
        out = x + out * self.res_scale

        return out


class Upsample(nn.Module):
    def __init__(self, n_channels: int):
        super().__init__()

        self.conv1 = upsample_conv(n_channels)
        self.shuffle = nn.PixelShuffle(2)

    def forward(self, x):
        out = self.conv1(x)
        out = self.shuffle(out)

        return out
