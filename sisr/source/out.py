import math
import random
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision.transforms.functional as F
from PIL import Image

from source.image_utils import DEFAULT_MEAN, DEFAULT_STD, build_transforms, denormalize_tensor

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _infer_square_size(flat_dim):
    if flat_dim % 3 != 0:
        raise ValueError("flat prediction size must be divisible by 3")
    side = int(math.sqrt(flat_dim // 3))
    if side * side * 3 != flat_dim:
        raise ValueError("flat prediction size must correspond to square RGB image")
    return side


def _to_hr_tensor(hr_tensor):
    if hr_tensor.ndim == 3:
        return hr_tensor
    if hr_tensor.ndim == 1:
        side = _infer_square_size(hr_tensor.shape[0])
        return hr_tensor.reshape(3, side, side)
    raise ValueError("hr tensor must have shape [C, H, W] or [C*H*W]")


def _decode_prediction(prediction, hr_height=None, hr_width=None):
    if prediction.ndim == 4:
        return prediction
    if prediction.ndim != 2:
        raise ValueError("unexpected prediction shape")

    if hr_height is None or hr_width is None:
        side = _infer_square_size(prediction.shape[1])
        hr_height, hr_width = side, side

    return prediction.reshape(prediction.shape[0], 3, hr_height, hr_width)


def _tensor_to_numpy_image(tensor, mean, std):
    tensor = denormalize_tensor(tensor.detach().cpu(), mean=mean, std=std)
    return tensor.permute(1, 2, 0).numpy()


def _tensor_to_pil_image(tensor, mean, std):
    tensor = denormalize_tensor(tensor.detach().cpu(), mean=mean, std=std)
    arr = (tensor * 255).byte().permute(1, 2, 0).numpy()
    return Image.fromarray(arr)


def _render_and_save_triplet(
    image_path,
    original,
    degraded,
    result,
    degraded_name,
    output_name,
):
    degraded_path = Path(image_path).parent / degraded_name
    output_path = Path(image_path).parent / output_name
    degraded.save(degraded_path)
    result.save(output_path)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    axes[0].imshow(original)
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(degraded)
    axes[1].set_title("Degraded")
    axes[1].axis("off")

    axes[2].imshow(result)
    axes[2].set_title("Model output")
    axes[2].axis("off")

    plt.tight_layout()
    plt.show()

    return str(degraded_path), str(output_path)


def _predict_linear_by_blocks(
    image,
    model,
    transform,
    mean,
    std,
    block_size,
    scale,
    device,
):
    width, height = image.size
    padded_w = math.ceil(width / block_size) * block_size
    padded_h = math.ceil(height / block_size) * block_size
    padded = Image.new("RGB", (padded_w, padded_h))
    padded.paste(image, (0, 0))

    result = Image.new("RGB", (padded_w, padded_h))

    with torch.no_grad():
        for top in range(0, padded_h, block_size):
            for left in range(0, padded_w, block_size):
                hr_block = padded.crop((left, top, left + block_size, top + block_size))
                lr_block = hr_block.resize(
                    (block_size // scale, block_size // scale),
                    Image.Resampling.BICUBIC,
                )
                inp = transform(lr_block).unsqueeze(0).to(device)
                pred = model(inp)
                pred = _decode_prediction(pred, block_size, block_size).squeeze(0).cpu()
                result.paste(_tensor_to_pil_image(pred, mean=mean, std=std), (left, top))

    result = result.crop((0, 0, width, height))
    degraded = image.resize(
        (max(1, width // scale), max(1, height // scale)),
        Image.Resampling.BICUBIC,
    )
    degraded = degraded.resize((width, height), Image.Resampling.BICUBIC)
    return degraded, result


def _predict_upsample_full_image(
    image,
    model,
    transform,
    mean,
    std,
    scale,
    device,
):
    width, height = image.size
    padded_w = math.ceil(width / scale) * scale
    padded_h = math.ceil(height / scale) * scale
    padded = Image.new("RGB", (padded_w, padded_h))
    padded.paste(image, (0, 0))

    lr_w = max(1, padded_w // scale)
    lr_h = max(1, padded_h // scale)
    lr = padded.resize((lr_w, lr_h), Image.Resampling.BICUBIC)

    with torch.no_grad():
        inp = transform(lr).unsqueeze(0).to(device)
        pred = model(inp)
        pred = _decode_prediction(pred, padded_h, padded_w).squeeze(0).cpu()

    result = _tensor_to_pil_image(pred, mean=mean, std=std).crop((0, 0, width, height))
    degraded = lr.resize((width, height), Image.Resampling.BICUBIC)
    return degraded, result


def _infer_output_mode(model):
    if hasattr(model, "last") and isinstance(model.last, nn.Sequential) and len(model.last) > 0:
        first = model.last[0]
        if isinstance(first, nn.AdaptiveAvgPool2d):
            return "linear"
        if isinstance(first, nn.Upsample):
            return "upsample"
    raise ValueError("cannot infer model output mode; pass out_mode explicitly")


def show_random_blocks(
    model,
    dataset,
    count=3,
    seed=None,
    mean=DEFAULT_MEAN,
    std=DEFAULT_STD,
    device=DEVICE,
):
    if len(dataset) == 0:
        raise ValueError("dataset is empty")

    if seed is not None:
        random.seed(seed)

    model = model.to(device)
    model.eval()

    count = min(count, len(dataset))
    indices = random.sample(range(len(dataset)), count)

    fig, axes = plt.subplots(count, 3, figsize=(10, 3 * count))
    if count == 1:
        axes = [axes]

    with torch.no_grad():
        for row_idx, idx in enumerate(indices):
            lr_tensor, hr_tensor = dataset[idx]
            hr_tensor = _to_hr_tensor(hr_tensor)
            hr_h, hr_w = hr_tensor.shape[1], hr_tensor.shape[2]

            pred = model(lr_tensor.unsqueeze(0).to(device))
            pred = _decode_prediction(pred, hr_h, hr_w).squeeze(0).cpu()

            lr_up = F.resize(
                lr_tensor,
                [hr_h, hr_w],
                interpolation=F.InterpolationMode.BICUBIC,
                antialias=True,
            )

            hr_img = _tensor_to_numpy_image(hr_tensor, mean=mean, std=std)
            lr_img = _tensor_to_numpy_image(lr_up, mean=mean, std=std)
            pred_img = _tensor_to_numpy_image(pred, mean=mean, std=std)

            axes[row_idx][0].imshow(hr_img)
            axes[row_idx][0].set_title("Original")
            axes[row_idx][0].axis("off")

            axes[row_idx][1].imshow(lr_img)
            axes[row_idx][1].set_title("Degraded")
            axes[row_idx][1].axis("off")

            axes[row_idx][2].imshow(pred_img)
            axes[row_idx][2].set_title("Model output")
            axes[row_idx][2].axis("off")

    plt.tight_layout()
    plt.show()


def show_full_image_prediction(
    image_path,
    model,
    transform=None,
    mean=DEFAULT_MEAN,
    std=DEFAULT_STD,
    block_size=32,
    scale=2,
    device=DEVICE,
    degraded_name="degraded.png",
    output_name="enhanced.png",
    out_mode="auto",
):
    if transform is None:
        transform = build_transforms(mean=mean, std=std)

    model = model.to(device)
    model.eval()

    image = Image.open(image_path).convert("RGB")
    mode = out_mode
    if mode == "auto":
        mode = _infer_output_mode(model)

    if mode == "linear":
        degraded, result = _predict_linear_by_blocks(
            image=image,
            model=model,
            transform=transform,
            mean=mean,
            std=std,
            block_size=block_size,
            scale=scale,
            device=device,
        )
    elif mode == "upsample":
        degraded, result = _predict_upsample_full_image(
            image=image,
            model=model,
            transform=transform,
            mean=mean,
            std=std,
            scale=scale,
            device=device,
        )
    else:
        raise ValueError("out_mode must be 'auto', 'linear', or 'upsample'")

    return _render_and_save_triplet(
        image_path=image_path,
        original=image,
        degraded=degraded,
        result=result,
        degraded_name=degraded_name,
        output_name=output_name,
    )


def process_image_blocks(image_path, model, device=None, block_size=32):
    if device is None:
        device = DEVICE
    return show_full_image_prediction(
        image_path=image_path,
        model=model,
        block_size=block_size,
        device=device,
    )


def show_random_predictions(
    dataset,
    model,
    mean=DEFAULT_MEAN,
    std=DEFAULT_STD,
    hr_block_size=96,
    num_images=3,
    seed=None,
):
    # hr_block_size kept for backward compatibility; it is controlled by dataset.patch_size
    _ = hr_block_size
    return show_random_blocks(
        model=model,
        dataset=dataset,
        count=num_images,
        seed=seed,
        mean=mean,
        std=std,
    )


def show_and_save_image_prediction(
    image_path,
    model,
    transform,
    mean,
    std,
    degraded_name="degraded.png",
    output_name="sr_output.png",
):
    return show_full_image_prediction(
        image_path=image_path,
        model=model,
        transform=transform,
        mean=mean,
        std=std,
        degraded_name=degraded_name,
        output_name=output_name,
    )
