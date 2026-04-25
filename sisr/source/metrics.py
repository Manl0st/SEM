import math

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from source.image_utils import denormalize_tensor

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _make_dataloader(dataset_or_loader, batch_size=1):
    if isinstance(dataset_or_loader, DataLoader):
        return dataset_or_loader
    return DataLoader(dataset_or_loader, batch_size=batch_size, shuffle=False)


def _infer_square_size(flattened_channels):
    if flattened_channels % 3 != 0:
        raise ValueError("flattened tensor size must be divisible by 3")
    side = int(math.sqrt(flattened_channels // 3))
    if side * side * 3 != flattened_channels:
        raise ValueError("flattened tensor size must correspond to a square image")
    return side


def _ensure_image_tensor(tensor):
    if tensor.ndim == 4:
        return tensor
    if tensor.ndim == 2:
        side = _infer_square_size(tensor.shape[1])
        return tensor.reshape(tensor.shape[0], 3, side, side)
    raise ValueError("metric expects tensor with shape [N, C, H, W] or [N, C*H*W]")


def _to_range(x, mean=None, std=None):
    x = _ensure_image_tensor(x)
    if mean is not None and std is not None:
        x = denormalize_tensor(x, mean=mean, std=std)
    return x.clamp(0.0, 1.0)


def _psnr(pred, target, mean=None, std=None, eps=1e-12):
    pred = _to_range(pred, mean, std)
    target = _to_range(target, mean, std)

    mse = F.mse_loss(pred, target, reduction="none")
    mse = mse.flatten(1).mean(dim=1)
    psnr = 10.0 * torch.log10(1.0 / (mse + eps))

    return psnr.mean()


def _gaussian(window_size, sigma, device):
    coords = torch.arange(window_size, device=device) - window_size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    return g / g.sum()


def _ssim(pred, target, mean=None, std=None, window_size=11):
    pred = _to_range(pred, mean, std)
    target = _to_range(target, mean, std)

    channels = pred.size(1)
    device = pred.device

    g = _gaussian(window_size, 1.5, device)
    window = (g[:, None] @ g[None, :]).unsqueeze(0).unsqueeze(0)
    window = window.expand(channels, 1, window_size, window_size)

    mu_x = F.conv2d(pred, window, padding=window_size // 2, groups=channels)
    mu_y = F.conv2d(target, window, padding=window_size // 2, groups=channels)

    sigma_x = F.conv2d(pred * pred, window, padding=window_size // 2, groups=channels) - mu_x**2
    sigma_y = F.conv2d(target * target, window, padding=window_size // 2, groups=channels) - mu_y**2
    sigma_xy = F.conv2d(pred * target, window, padding=window_size // 2, groups=channels) - mu_x * mu_y

    c1 = 0.01**2
    c2 = 0.03**2

    ssim = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x**2 + mu_y**2 + c1) * (sigma_x + sigma_y + c2)
    )

    return ssim.mean()


@torch.no_grad()
def evaluate_model(
    metric,
    model,
    dataset_or_loader,
    batch_size=1,
    device=DEVICE,
    mean=None,
    std=None,
):
    loader = _make_dataloader(dataset_or_loader, batch_size)

    model = model.to(device)
    model.eval()

    if metric == "psnr":
        metric_fn = _psnr
    elif metric == "ssim":
        metric_fn = _ssim
    else:
        raise ValueError("metric must be 'psnr' or 'ssim'")

    total = 0.0
    count = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        pred = model(x)
        score = metric_fn(pred, y, mean=mean, std=std)

        n = x.size(0)
        total += score.item() * n
        count += n

    return total / count
