import torch
import torch.nn as nn
import torchvision.transforms.functional as F
import torchvision.transforms.v2 as tfs

augmentations = tfs.Compose(
    [
        tfs.RandomHorizontalFlip(),
        tfs.RandomChoice(
            [
                tfs.Lambda(lambda x: x),
                tfs.Lambda(lambda x: F.rotate(x, 90)),
                tfs.Lambda(lambda x: F.rotate(x, 180)),
                tfs.Lambda(lambda x: F.rotate(x, 270)),
            ]
        ),
    ]
)

transforms = tfs.Compose(
    [
        tfs.ToImage(),
        tfs.ToDtype(torch.float32, scale=True),
        tfs.Normalize(mean=(0.4488, 0.4371, 0.4040), std=(1, 1, 1)),
    ]
)

loss_func = nn.L1Loss()
batch_size = 16
learning_rate = 1e-4
epochs = 25
