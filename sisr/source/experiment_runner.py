import json
import os
from dataclasses import asdict, dataclass, fields
from itertools import product
from pathlib import Path

import pandas as pd
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

import source.config as config
import source.metrics as metrics
from source.dataset_CIFAR10 import SRDataset as CIFAR10SuperResolutionDataset
from source.dataset_DIV2K import DIV2KSuperResolutionDataset
from source.main import train
from source.model import SRResNet

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class ExperimentConfig:
    name: str
    out_mode: str
    n_channels: int
    n_res_blocks: int
    bm: bool
    pool: bool
    dropout: bool
    optimizer_name: str
    lr: float
    weight_decay: float = 0.0
    momentum: float = 0.9
    res_scale: float = 1.0
    img_res: int = 32
    batch_size: int = config.batch_size
    patch_size: int = 96
    epochs: int = 10


def build_model(cfg: ExperimentConfig):
    return SRResNet(
        n_channels=cfg.n_channels,
        n_res_blocks=cfg.n_res_blocks,
        out=cfg.out_mode,
        bm=cfg.bm,
        pool=cfg.pool,
        dropout=cfg.dropout,
        res_scale=cfg.res_scale,
        img_res=cfg.img_res,
    )


def build_optimizer(model: torch.nn.Module, cfg: ExperimentConfig):
    if cfg.optimizer_name.lower() == "sgd":
        return optim.SGD(
            params=model.parameters(),
            lr=cfg.lr,
            momentum=cfg.momentum,
            weight_decay=cfg.weight_decay,
        )
    if cfg.optimizer_name.lower() == "adam":
        return optim.Adam(
            params=model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )
    raise ValueError("optimizer_name must be 'sgd' or 'adam'")


def create_div2k_loaders(
    data_root,
    batch_size,
    patch_size,
    num_workers=0,
):
    train_dataset = DIV2KSuperResolutionDataset(
        path=data_root,
        train=True,
        patch_size=patch_size,
        transform=config.transforms,
        augmentation=config.augmentations,
    )
    valid_dataset = DIV2KSuperResolutionDataset(
        path=data_root,
        train=False,
        patch_size=patch_size,
        transform=config.transforms,
        augmentation=None,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_dataset, valid_dataset, train_loader, valid_loader


def create_cifar10_loaders(
    data_root,
    batch_size,
    patch_size,
    flatten_hr=False,
    num_workers=0,
):
    train_dataset = CIFAR10SuperResolutionDataset(
        path=data_root,
        train=True,
        hr_patch=patch_size,
        transform=config.transforms,
        augmentation=config.augmentations,
        flatten_hr=flatten_hr,
    )
    valid_dataset = CIFAR10SuperResolutionDataset(
        path=data_root,
        train=False,
        hr_patch=patch_size,
        transform=config.transforms,
        augmentation=None,
        flatten_hr=flatten_hr,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_dataset, valid_dataset, train_loader, valid_loader


def run_experiment(
    cfg: ExperimentConfig,
    data_root,
    max_steps_per_epoch=None,
    evaluate=True,
    epochs_override=None,
    show_progress=True,
    artifacts_root=None,
    save_model=False,
):
    if cfg.out_mode == "linear":
        train_dataset, valid_dataset, train_loader, valid_loader = create_cifar10_loaders(
            data_root=data_root,
            batch_size=cfg.batch_size,
            patch_size=cfg.img_res,
            flatten_hr=True,
        )
        dataset_kind = "cifar10"
    elif cfg.out_mode == "upsample":
        train_dataset, valid_dataset, train_loader, valid_loader = create_div2k_loaders(
            data_root=data_root,
            batch_size=cfg.batch_size,
            patch_size=cfg.patch_size,
        )
        dataset_kind = "div2k"
    else:
        raise ValueError("out_mode must be 'linear' or 'upsample'")

    model = build_model(cfg)
    optimizer = build_optimizer(model, cfg)

    model = train(
        model=model,
        train_data=train_loader,
        optimizer=optimizer,
        epochs=cfg.epochs if epochs_override is None else epochs_override,
        max_steps_per_epoch=max_steps_per_epoch,
        show_progress=show_progress,
    )

    result = asdict(cfg)
    result["dataset_kind_resolved"] = dataset_kind
    result["num_train_samples"] = len(train_dataset)
    result["num_valid_samples"] = len(valid_dataset)

    if evaluate:
        result["psnr"] = metrics.evaluate_model(
            metric="psnr",
            model=model,
            dataset_or_loader=valid_loader,
            device=DEVICE,
            mean=config.MEAN,
            std=config.STD,
        )
        result["ssim"] = metrics.evaluate_model(
            metric="ssim",
            model=model,
            dataset_or_loader=valid_loader,
            device=DEVICE,
            mean=config.MEAN,
            std=config.STD,
        )

    if save_model:
        run_dir, model_path = save_experiment_artifacts(
            model=model,
            cfg=cfg,
            result=result,
            artifacts_root=artifacts_root,
        )
        result["artifact_dir"] = run_dir
        result["model_path"] = model_path

    return model, valid_dataset, result


def build_large_upsample_grid():
    channels_values = [32, 64, 96, 128]
    res_blocks_values = [2, 4, 6, 8]
    bm_values = [True, False]
    pool_values = [True, False]
    dropout_values = [False, True]
    optimizer_values = ["sgd", "adam"]
    lr_map = {"sgd": 1e-2, "adam": 1e-3}
    epochs = 10

    return build_upsample_grid_from_space(
        channels_values=channels_values,
        res_blocks_values=res_blocks_values,
        bm_values=bm_values,
        pool_values=pool_values,
        dropout_values=dropout_values,
        optimizer_values=optimizer_values,
        lr_map=lr_map,
        patch_size=96,
        epochs=epochs,
    )


def build_linear_baseline_config():
    return ExperimentConfig(
        name="linear_baseline_cifar10_32",
        out_mode="linear",
        n_channels=128,
        n_res_blocks=4,
        bm=True,
        pool=True,
        dropout=False,
        optimizer_name="sgd",
        lr=1e-1,
        img_res=32,
        patch_size=32,
        epochs=10,
    )


def build_upsample_grid_from_space(
    channels_values,
    res_blocks_values,
    bm_values,
    pool_values,
    dropout_values,
    optimizer_values,
    lr_map,
    patch_size=96,
    epochs=10,
):
    configs = []
    for idx, values in enumerate(
        product(
            channels_values,
            res_blocks_values,
            bm_values,
            pool_values,
            dropout_values,
            optimizer_values,
        ),
        start=1,
    ):
        n_channels, n_res_blocks, bm, pool, dropout, optimizer_name = values
        cfg = ExperimentConfig(
            name=f"upsample_{idx:04d}",
            out_mode="upsample",
            n_channels=n_channels,
            n_res_blocks=n_res_blocks,
            bm=bm,
            pool=pool,
            dropout=dropout,
            optimizer_name=optimizer_name,
            lr=lr_map[optimizer_name],
            patch_size=patch_size,
            epochs=epochs,
        )
        configs.append(cfg)
    return configs


def save_experiment_artifacts(model, cfg: ExperimentConfig, result, artifacts_root=None):
    root = Path(artifacts_root or "artifacts")
    run_dir = root / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)

    model_path = run_dir / "model.pth"
    config_path = run_dir / "config.json"
    result_path = run_dir / "result.json"

    torch.save(model.state_dict(), model_path)
    config_path.write_text(json.dumps(asdict(cfg), ensure_ascii=False, indent=2), encoding="utf-8")
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    return str(run_dir), str(model_path)


def get_config_by_name(model_name, configs):
    for cfg in configs:
        if cfg.name == model_name:
            return cfg
    raise ValueError(f"configuration '{model_name}' not found")


def load_config_from_artifacts(model_name, artifacts_root="artifacts"):
    config_path = Path(artifacts_root) / model_name / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"config file not found: {config_path}")
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    valid_keys = {f.name for f in fields(ExperimentConfig)}
    filtered_payload = {k: v for k, v in payload.items() if k in valid_keys}
    return ExperimentConfig(**filtered_payload)


def load_saved_results_dataframe(
    artifacts_root="artifacts",
    configs=None,
    sort_by="psnr",
    ascending=False,
):
    root = Path(artifacts_root)
    if not root.exists():
        return pd.DataFrame()

    allowed_names = None
    if configs is not None:
        allowed_names = {cfg.name for cfg in configs}

    rows = []
    for run_dir in sorted(root.iterdir()):
        if not run_dir.is_dir():
            continue
        model_name = run_dir.name
        if allowed_names is not None and model_name not in allowed_names:
            continue

        result_path = run_dir / "result.json"
        config_path = run_dir / "config.json"
        model_path = run_dir / "model.pth"

        row = {
            "name": model_name,
            "artifact_dir": str(run_dir),
            "model_path": str(model_path),
            "has_model": model_path.exists(),
            "has_result": result_path.exists(),
            "has_config": config_path.exists(),
        }

        if result_path.exists():
            row.update(json.loads(result_path.read_text(encoding="utf-8")))
        if config_path.exists():
            cfg_payload = json.loads(config_path.read_text(encoding="utf-8"))
            for key, value in cfg_payload.items():
                if key not in row:
                    row[key] = value

        row["name"] = model_name
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    if sort_by is not None and sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=ascending).reset_index(drop=True)
    return df


def load_saved_model(model_name, configs=None, artifacts_root="artifacts", device=DEVICE):
    cfg = None
    if configs is not None:
        try:
            cfg = get_config_by_name(model_name, configs)
        except ValueError:
            cfg = None
    if cfg is None:
        cfg = load_config_from_artifacts(model_name=model_name, artifacts_root=artifacts_root)

    model_path = Path(artifacts_root) / model_name / "model.pth"

    if not model_path.exists():
        raise FileNotFoundError(f"model file not found: {model_path}")

    model = build_model(cfg)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model, cfg, str(model_path)


def show_predictions_for_saved_model(
    model_name,
    configs=None,
    artifacts_root="artifacts",
    data_root=None,
    image_path=None,
    blocks_count=3,
    mean=None,
    std=None,
    block_size=32,
    scale=2,
):
    from source.out import show_full_image_prediction, show_random_blocks

    if mean is None:
        mean = config.MEAN
    if std is None:
        std = config.STD

    model, cfg, model_path = load_saved_model(
        model_name=model_name,
        configs=configs,
        artifacts_root=artifacts_root,
        device=DEVICE,
    )

    if cfg.out_mode == "linear":
        root = data_root or "data\\CIFAR10"
        _, valid_dataset, _, _ = create_cifar10_loaders(
            data_root=root,
            batch_size=cfg.batch_size,
            patch_size=cfg.img_res,
            flatten_hr=True,
        )
        dataset_kind = "cifar10"
    elif cfg.out_mode == "upsample":
        root = data_root or "data\\DIV2K"
        _, valid_dataset, _, _ = create_div2k_loaders(
            data_root=root,
            batch_size=cfg.batch_size,
            patch_size=cfg.patch_size,
        )
        dataset_kind = "div2k"
    else:
        raise ValueError("out_mode must be 'linear' or 'upsample'")

    show_random_blocks(
        model=model,
        dataset=valid_dataset,
        count=blocks_count,
        mean=mean,
        std=std,
        device=DEVICE,
    )

    if image_path is not None and os.path.exists(image_path):
        show_full_image_prediction(
            image_path=image_path,
            model=model,
            mean=mean,
            std=std,
            block_size=block_size,
            scale=scale,
            device=DEVICE,
            out_mode=cfg.out_mode,
        )

    return {
        "model_name": model_name,
        "model_path": model_path,
        "out_mode": cfg.out_mode,
        "dataset_kind": dataset_kind,
    }
