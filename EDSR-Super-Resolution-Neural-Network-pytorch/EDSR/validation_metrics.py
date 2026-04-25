from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as nnf
import torch.utils.data as data
import torchvision.transforms.v2 as tfs
from PIL import Image

import config
from dataset import SRDataset
from model import SR_NN

DEFAULT_MEAN = (0.4488, 0.4371, 0.4040)
DEFAULT_SCALE = 2
_THIS_DIR = Path(__file__).resolve().parent
_DEFAULT_DATA_DIR = _THIS_DIR / "data"
_DEFAULT_WEIGHTS_PATH = _THIS_DIR.parent / "model" / "EDSR.pth"

_TO_IN = tfs.Compose(
    [
        tfs.ToImage(),
        tfs.ToDtype(torch.float32, scale=True),
        tfs.Normalize(mean=DEFAULT_MEAN, std=(1.0, 1.0, 1.0)),
    ]
)
_TO_OUT = tfs.Compose(
    [
        tfs.Normalize(
            mean=(-DEFAULT_MEAN[0], -DEFAULT_MEAN[1], -DEFAULT_MEAN[2]),
            std=(1.0, 1.0, 1.0),
        ),
    ]
)


def _resolve_device(device: Optional[str]) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(
    weights_path: Optional[str] = None,
    device: Optional[str] = None,
    n_channels: int = 64,
    n_res_blocks: int = 16,
) -> Tuple[SR_NN, torch.device]:
    resolved_device = _resolve_device(device)
    path = Path(weights_path) if weights_path is not None else _DEFAULT_WEIGHTS_PATH

    model = SR_NN(n_channels, n_res_blocks)
    state = torch.load(path, map_location=resolved_device)
    model.load_state_dict(state)
    model.to(resolved_device)
    model.eval()
    return model, resolved_device


def denormalize_tensor(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 3:
        mean = x.new_tensor(DEFAULT_MEAN).view(-1, 1, 1)
    elif x.ndim == 4:
        mean = x.new_tensor(DEFAULT_MEAN).view(1, -1, 1, 1)
    else:
        raise ValueError("Expected CHW or NCHW tensor.")
    return x + mean


def _psnr_batch(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    mse = torch.mean((pred - target) ** 2, dim=(1, 2, 3))
    return 10.0 * torch.log10((1.0 / (mse + eps)))


def _gaussian_window(
    channels: int,
    window_size: int,
    sigma: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    kernel_1d = torch.exp(-(coords**2) / (2 * sigma**2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    kernel_2d = kernel_2d.view(1, 1, window_size, window_size)
    return kernel_2d.repeat(channels, 1, 1, 1)


def _safe_window_size(height: int, width: int, default_size: int) -> int:
    size = min(default_size, height, width)
    if size % 2 == 0:
        size -= 1
    return max(size, 1)


def _ssim_batch(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
) -> torch.Tensor:
    _, channels, height, width = pred.shape
    local_window_size = _safe_window_size(height, width, window_size)
    window = _gaussian_window(
        channels=channels,
        window_size=local_window_size,
        sigma=sigma,
        device=pred.device,
        dtype=pred.dtype,
    )
    padding = local_window_size // 2

    mu_pred = nnf.conv2d(pred, window, padding=padding, groups=channels)
    mu_target = nnf.conv2d(target, window, padding=padding, groups=channels)

    mu_pred_sq = mu_pred * mu_pred
    mu_target_sq = mu_target * mu_target
    mu_pred_target = mu_pred * mu_target

    sigma_pred_sq = nnf.conv2d(pred * pred, window, padding=padding, groups=channels) - mu_pred_sq
    sigma_target_sq = (
        nnf.conv2d(target * target, window, padding=padding, groups=channels) - mu_target_sq
    )
    sigma_pred_target = (
        nnf.conv2d(pred * target, window, padding=padding, groups=channels) - mu_pred_target
    )

    c1 = 0.01**2
    c2 = 0.03**2

    numerator = (2 * mu_pred_target + c1) * (2 * sigma_pred_target + c2)
    denominator = (mu_pred_sq + mu_target_sq + c1) * (sigma_pred_sq + sigma_target_sq + c2)
    ssim_map = numerator / denominator
    return ssim_map.mean(dim=(1, 2, 3))


@torch.inference_mode()
def compute_validation_metrics(
    model: Optional[SR_NN] = None,
    weights_path: Optional[str] = None,
    data_dir: Optional[str] = None,
    batch_size: int = 1,
    num_workers: int = 0,
    device: Optional[str] = None,
    max_images: Optional[int] = None,
) -> Dict[str, float | int]:
    resolved_data_dir = Path(data_dir) if data_dir is not None else _DEFAULT_DATA_DIR
    if model is None:
        model, resolved_device = load_model(weights_path=weights_path, device=device)
    else:
        if device is None:
            resolved_device = next(model.parameters()).device
        else:
            resolved_device = _resolve_device(device)
        model.to(resolved_device)
        model.eval()

    dataset = SRDataset(path=str(resolved_data_dir), train=False, transform=config.transforms)
    loader = data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(resolved_device.type == "cuda"),
    )

    psnr_total = 0.0
    ssim_total = 0.0
    sample_count = 0

    for lr_batch, hr_batch in loader:
        if max_images is not None:
            remaining = max_images - sample_count
            if remaining <= 0:
                break
            if lr_batch.size(0) > remaining:
                lr_batch = lr_batch[:remaining]
                hr_batch = hr_batch[:remaining]

        lr_batch = lr_batch.to(resolved_device, non_blocking=True)
        hr_batch = hr_batch.to(resolved_device, non_blocking=True)

        sr_batch = model(lr_batch)

        sr_batch = torch.clamp(denormalize_tensor(sr_batch), 0.0, 1.0)
        hr_batch = torch.clamp(denormalize_tensor(hr_batch), 0.0, 1.0)

        psnr_values = _psnr_batch(sr_batch, hr_batch)
        ssim_values = _ssim_batch(sr_batch, hr_batch)

        psnr_total += psnr_values.sum().item()
        ssim_total += ssim_values.sum().item()
        sample_count += lr_batch.size(0)

    if sample_count == 0:
        raise RuntimeError("Validation dataset is empty.")

    return {
        "psnr": psnr_total / sample_count,
        "ssim": ssim_total / sample_count,
        "num_images": sample_count,
    }


@torch.inference_mode()
def super_resolve_patch(
    model: SR_NN,
    lr_patch: Image.Image,
    device: Optional[str] = None,
) -> Image.Image:
    if device is None:
        resolved_device = next(model.parameters()).device
    else:
        resolved_device = _resolve_device(device)
        model.to(resolved_device)
    model.eval()
    x = _TO_IN(lr_patch).unsqueeze(0).to(resolved_device)
    y = model(x).squeeze(0).cpu()
    y = _TO_OUT(y)
    y = torch.clamp(y, 0.0, 1.0)
    return tfs.ToPILImage()(y)


def degrade_patch(hr_patch: Image.Image, scale: int = DEFAULT_SCALE) -> Image.Image:
    width, height = hr_patch.size
    return hr_patch.resize(
        (width // scale, height // scale),
        resample=Image.Resampling.BICUBIC,
    )
