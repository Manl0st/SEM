import torch.nn as nn

from source.image_utils import (
    DEFAULT_MEAN,
    DEFAULT_STD,
    build_augmentations,
    build_transforms,
)

MEAN = DEFAULT_MEAN
STD = DEFAULT_STD

augmentations = build_augmentations()
transforms = build_transforms()

loss_func = nn.L1Loss()
batch_size = 16
