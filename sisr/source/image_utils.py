import torch
import torchvision.transforms.functional as F
import torchvision.transforms.v2 as tfs

# Computed on data/DIV2K/train in this project.
DEFAULT_MEAN = (0.44891473166169815, 0.4372652664943737, 0.40426588833668614)
DEFAULT_STD = (0.28322079768069564, 0.2689030525001262, 0.2907215176078582)


def build_augmentations():
    return tfs.Compose(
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


def build_transforms(mean=DEFAULT_MEAN, std=DEFAULT_STD):
    return tfs.Compose(
        [
            tfs.ToImage(),
            tfs.ToDtype(torch.float32, scale=True),
            tfs.Normalize(mean=mean, std=std),
        ]
    )


def denormalize_tensor(image, mean=DEFAULT_MEAN, std=DEFAULT_STD):
    if image.ndim not in (3, 4):
        raise ValueError("expected image tensor with shape [C, H, W] or [N, C, H, W]")

    device = image.device
    dtype = image.dtype
    mean_tensor = torch.tensor(mean, device=device, dtype=dtype)
    std_tensor = torch.tensor(std, device=device, dtype=dtype)

    if image.ndim == 3:
        mean_tensor = mean_tensor.view(-1, 1, 1)
        std_tensor = std_tensor.view(-1, 1, 1)
    else:
        mean_tensor = mean_tensor.view(1, -1, 1, 1)
        std_tensor = std_tensor.view(1, -1, 1, 1)

    return (image * std_tensor + mean_tensor).clamp(0.0, 1.0)
