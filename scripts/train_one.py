#!/usr/bin/env python3
"""Train one segmentation model inside the unified benchmark framework."""

from __future__ import annotations

import argparse
import csv
import hashlib
import platform
import subprocess
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Mapping

import torch
from torch.utils.data import ConcatDataset, DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import build_dataset, build_eval_transforms, build_train_transforms, normalize_dataset_name
from src.engine import Trainer
from src.losses import BCEDiceLoss, DiceLoss, StructureLoss
from src.models import build_model
from src.utils import (
    ExperimentPaths,
    dump_yaml,
    get_logger,
    load_yaml,
    resolve_device,
    seed_everything,
    should_pin_memory,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train one model.")
    parser.add_argument("--model", type=str, required=True, help="Registered model name, e.g. unet, pranet, or dapr_unet")
    parser.add_argument("--dataset", type=str, default="kvasir_seg", help="Dataset key. Supports all datasets registered in src/datasets/registry.py.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output-root", type=str, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--recovery-path", type=str, default=None, help="Atomic epoch checkpoint; restore full state if present.")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--train-datasets", type=str, default=None,
                        help="Comma-separated source datasets; loads only their train manifests.")
    parser.add_argument("--train-split-file", type=str, default=None,
                        help="Optional training-only subset manifest, for low-data experiments.")
    parser.add_argument("--val-dataset", type=str, default=None,
                        help="Validation dataset (must not be an external target test set).")
    return parser.parse_args()


def _deep_update(base: Dict[str, Any], updates: Mapping[str, Any]) -> Dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config_from_args(args: argparse.Namespace) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "experiment": {"output_root": str(PROJECT_ROOT), "name": None},
        "data": {"dataset": normalize_dataset_name(args.dataset), "root": "data", "image_size": 352, "batch_size": 8, "num_workers": 4, "pin_memory": True},
        "train": {
            "epochs": 30,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "optimizer": "adamw",
            "scheduler": "cosine",
            "mixed_precision": True,
            "grad_clip": None,
            "seed": 42,
            "loss": "bce_dice",
            "threshold": 0.5,
            "aux_loss_weight": 1.0,
            "use_aux_outputs_loss": True,
            "use_boundary_loss": True,
            "gradient_accumulation_steps": 1,
            "save_metric": "dice",
            "save_metric_mode": "max",
        },
        "model": {"name": args.model},
    }
    if args.config:
        _deep_update(cfg, load_yaml(args.config))
    overrides: Dict[str, Any] = {}
    overrides.setdefault("data", {})["dataset"] = normalize_dataset_name(args.dataset)
    if args.data_root is not None:
        overrides.setdefault("data", {})["root"] = args.data_root
    if args.image_size is not None:
        overrides.setdefault("data", {})["image_size"] = args.image_size
    if args.batch_size is not None:
        overrides.setdefault("data", {})["batch_size"] = args.batch_size
    if args.num_workers is not None:
        overrides.setdefault("data", {})["num_workers"] = args.num_workers
    if args.epochs is not None:
        overrides.setdefault("train", {})["epochs"] = args.epochs
        # A CLI horizon override must not retain the 30-epoch cosine horizon.
        overrides["train"]["t_max"] = args.epochs
    if args.lr is not None:
        overrides.setdefault("train", {})["lr"] = args.lr
    if args.device is not None:
        overrides.setdefault("train", {})["device"] = args.device
    if args.output_root is not None:
        overrides.setdefault("experiment", {})["output_root"] = args.output_root
    if args.seed is not None:
        overrides.setdefault("train", {})["seed"] = args.seed
    if args.train_datasets is not None:
        overrides.setdefault("data", {})["train_datasets"] = [normalize_dataset_name(n.strip()) for n in args.train_datasets.split(",") if n.strip()]
    if args.train_split_file is not None:
        overrides.setdefault("data", {})["train_split_file"] = args.train_split_file
    if args.val_dataset is not None:
        overrides.setdefault("data", {})["val_dataset"] = normalize_dataset_name(args.val_dataset)
    _deep_update(cfg, overrides)
    cfg["model"]["name"] = args.model
    cfg["data"]["dataset"] = normalize_dataset_name(cfg["data"].get("dataset", args.dataset))
    return cfg


def build_dataloaders(cfg: Dict[str, Any]) -> tuple[DataLoader, DataLoader]:
    data_cfg = cfg["data"]
    image_size = int(data_cfg.get("image_size", 352))
    dataset_name = normalize_dataset_name(data_cfg.get("dataset", "kvasir_seg"))

    source_names = data_cfg.get("train_datasets") or [dataset_name]
    if isinstance(source_names, str):
        source_names = [s.strip() for s in source_names.split(",") if s.strip()]
    source_names = [normalize_dataset_name(s) for s in source_names]
    if data_cfg.get("train_datasets"):
        # KvasirSegDataset otherwise silently loads ALL samples when a split is missing.
        root = Path(data_cfg.get("root", "data"))
        for source in source_names:
            candidates = [root / "splits" / source / "train.txt", root / "splits" / f"{source}_train.txt", root / "splits" / "train.txt"]
            if not any(path.is_file() for path in candidates):
                raise FileNotFoundError(f"Missing explicit training split for {source}: {candidates}")
        source = normalize_dataset_name(data_cfg.get("val_dataset", source_names[0]))
        candidates = [root / "splits" / source / "val.txt", root / "splits" / f"{source}_val.txt", root / "splits" / "val.txt"]
        if not any(path.is_file() for path in candidates):
            raise FileNotFoundError(f"Missing explicit validation split for {source}: {candidates}")
    if not source_names or len(set(source_names)) != len(source_names):
        raise ValueError("train_datasets must be a nonempty list of unique names")
    val_name = normalize_dataset_name(data_cfg.get("val_dataset", source_names[0]))
    if val_name not in source_names:
        raise ValueError("Validation must come from a source dataset, not an external test dataset")
    subset_manifest = data_cfg.get("train_split_file")
    if subset_manifest and len(source_names) != 1:
        raise ValueError("train_split_file supports one training source; use explicit combined manifests for multi-source subsets")
    train_parts = [build_dataset(
        name=name,
        root=data_cfg.get("root", "data"),
        split="train",
        split_file=subset_manifest,
        image_size=image_size,
        transform=build_train_transforms(image_size=image_size, preset=str(data_cfg.get("augmentation", "baseline"))),
    ) for name in source_names]
    # Respect per-dataset train manifests; never train using test splits.
    train_ds = train_parts[0] if len(train_parts) == 1 else ConcatDataset(train_parts)
    val_ds = build_dataset(
        name=val_name,
        root=data_cfg.get("root", "data"),
        split="val",
        image_size=image_size,
        transform=build_eval_transforms(image_size=image_size),
    )
    batch_size = int(data_cfg.get("batch_size", 8))
    num_workers = int(data_cfg.get("num_workers", 4))
    pin_memory = bool(data_cfg.get("pin_memory", should_pin_memory(cfg["train"].get("device"))))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    return train_loader, val_loader


def build_loss(loss_name: str):
    name = loss_name.lower()
    if name == "dice":
        return DiceLoss(from_logits=True)
    if name in {"bce_dice", "bcedice"}:
        return BCEDiceLoss()
    if name == "structure":
        return StructureLoss()
    raise ValueError(f"Unsupported loss: {loss_name}")


def build_optimizer(model: torch.nn.Module, cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    train_cfg = cfg["train"]
    lr = float(train_cfg.get("lr", 1e-3))
    weight_decay = float(train_cfg.get("weight_decay", 0.0))
    opt_name = str(train_cfg.get("optimizer", "adamw")).lower()
    if opt_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if opt_name == "sgd":
        momentum = float(train_cfg.get("momentum", 0.9))
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=True)
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: Dict[str, Any]):
    train_cfg = cfg["train"]
    name = str(train_cfg.get("scheduler", "cosine")).lower()
    epochs = int(train_cfg.get("epochs", 30))
    if name == "none":
        return None
    if name == "step":
        step_size = int(train_cfg.get("step_size", max(epochs // 3, 1)))
        gamma = float(train_cfg.get("gamma", 0.1))
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    if name == "plateau":
        factor = float(train_cfg.get("gamma", 0.5))
        patience = int(train_cfg.get("plateau_patience", 3))
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=factor, patience=patience)
    t_max = int(train_cfg.get("t_max", epochs))
    eta_min = float(train_cfg.get("eta_min", 1e-6))
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(t_max, 1), eta_min=eta_min)


def unwrap_state_dict(checkpoint: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    if "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    if "model" in checkpoint and isinstance(checkpoint["model"], dict):
        return checkpoint["model"]
    return checkpoint


def save_json(data: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def save_history_csv(history: list[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        return
    fieldnames = list(history[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def main() -> None:
    args = parse_args()
    cfg = load_config_from_args(args)
    seed_everything(
        int(cfg["train"].get("seed", 42)),
        deterministic=bool(cfg["train"].get("deterministic", True)),
        warn_only=bool(cfg["train"].get("deterministic_warn_only", True)),
    )

    model_name = cfg["model"].get("name", args.model)
    if model_name in ("afdseg", "transunet"):
        from src.models.official.source417 import resolve_source_config
        cfg["model"] = resolve_source_config(model_name, cfg["model"])
    exp_name = cfg["experiment"].get("name") or model_name
    output_root = Path(cfg["experiment"].get("output_root", PROJECT_ROOT))
    exp_paths = ExperimentPaths.create(output_root, experiment_name=exp_name)
    logger = get_logger(name=f"train_{model_name}", log_file=exp_paths.logs / "train.log")
    resolved_device = resolve_device(cfg["train"].get("device"))
    cfg["train"]["device"] = resolved_device
    cfg["data"]["pin_memory"] = bool(cfg["data"].get("pin_memory", should_pin_memory(resolved_device)))
    logger.info(f"Training model: {model_name}")
    logger.info(f"Dataset: {cfg['data'].get('dataset')} | Device: {resolved_device}")
    dump_yaml(cfg, exp_paths.root / "resolved_train_config.yaml")
    # Machine-readable provenance for reviewer reruns; no training behavior changes.
    data_root = Path(cfg["data"].get("root", "data"))
    dataset_names = cfg["data"].get("train_datasets") or [cfg["data"].get("dataset", "kvasir_seg")]
    if isinstance(dataset_names, str):
        dataset_names = [v.strip() for v in dataset_names.split(",") if v.strip()]
    datasets_and_splits = [(v, "train") for v in dataset_names]
    datasets_and_splits.append((cfg["data"].get("val_dataset", dataset_names[0]), "val"))
    split_records = []
    for dataset, split in datasets_and_splits:
        possible = [data_root / "splits" / dataset / f"{split}.txt",
                    data_root / "splits" / f"{dataset}_{split}.txt",
                    data_root / "splits" / f"{split}.txt"]
        selected = next((candidate for candidate in possible if candidate.is_file()), None)
        split_records.append({"dataset": dataset, "split": split,
                              "file": str(selected) if selected else None,
                              "sha256": hashlib.sha256(selected.read_bytes()).hexdigest() if selected else None})
    revision_tag = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                                  capture_output=True, text=True, check=False)
    save_json({"python": platform.python_version(), "torch": torch.__version__,
               "cuda_available": torch.cuda.is_available(),
               "gpu_name": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
               "git_commit": revision_tag.stdout.strip() if revision_tag.returncode == 0 else None,
               "model": model_name, "train_seed": cfg["train"].get("seed"),
               "split_manifests": split_records}, exp_paths.root / "training_provenance.json")

    train_loader, val_loader = build_dataloaders(cfg)
    model_cfg = {k: v for k, v in cfg["model"].items() if k != "name"}
    model = build_model(model_name, config=model_cfg)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    loss_fn = build_loss(str(cfg["train"].get("loss", "bce_dice")))
    aux_loss_name = str(cfg["train"].get("aux_loss", cfg["train"].get("loss", "bce_dice")))
    aux_loss_fn = build_loss(aux_loss_name) if cfg["train"].get("aux_output_weights") is not None else None
    boundary_loss_name = cfg["train"].get("boundary_loss")
    boundary_loss_fn = build_loss(str(boundary_loss_name)) if boundary_loss_name else None

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        aux_loss_fn=aux_loss_fn,
        aux_weights=cfg["train"].get("aux_output_weights"),
        boundary_loss_fn=boundary_loss_fn,
        boundary_weight=float(cfg["train"].get("boundary_weight", 0.0)),
        device=resolved_device,
        scheduler=scheduler,
        mixed_precision=bool(cfg["train"].get("mixed_precision", True)),
        grad_clip=cfg["train"].get("grad_clip"),
        aux_loss_weight=float(cfg["train"].get("aux_loss_weight", 1.0)),
        aux_warmup_epochs=int(cfg["train"].get("aux_warmup_epochs", 0)),
        aux_ramp_epochs=int(cfg["train"].get("aux_ramp_epochs", 0)),
        threshold=float(cfg["train"].get("threshold", 0.5)),
        logger=logger,
        debug_logits=bool(cfg["train"].get("debug_logits", False)),
        debug_logits_interval=int(cfg["train"].get("debug_logits_interval", 1)),
        include_aux_loss_in_eval=bool(cfg.get("eval", {}).get("include_aux_loss", False)),
        use_aux_outputs_loss=bool(cfg["train"].get("use_aux_outputs_loss", True)),
        use_boundary_loss=bool(cfg["train"].get("use_boundary_loss", True)),
        gradient_accumulation_steps=int(cfg["train"].get("gradient_accumulation_steps", 1)),
    )

    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(unwrap_state_dict(checkpoint), strict=True)
        logger.info(f"Resumed from checkpoint: {args.resume}")

    from src.engine.recovery import signature
    if args.recovery_path:
        # Prepared PNG content, not absolute paths, determines recovery compatibility.
        digest = hashlib.sha256()
        for dataset in sorted(set(dataset_names + [cfg["data"].get("val_dataset", dataset_names[0])])):
            folder = data_root / "processed" / dataset
            for directory in (f"images_{cfg['data']['image_size']}", f"masks_{cfg['data']['image_size']}"):
                for path in sorted((folder / directory).glob("*.png")):
                    digest.update((dataset + "/" + directory + "/" + path.name).encode())
                    digest.update(hashlib.sha256(path.read_bytes()).digest())
        split_records.append({"dataset":"prepared_content","split":"all","sha256":digest.hexdigest()})
    if args.resume and args.recovery_path:
        raise ValueError("Use either weights-only --resume or full --recovery-path, not both")
    history = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=int(cfg["train"].get("epochs", 30)),
        metric_for_plateau=str(cfg["train"].get("plateau_metric", "loss")),
        monitor=str(cfg["train"].get("save_metric", "dice")),
        monitor_mode=str(cfg["train"].get("save_metric_mode", "max")),
        recovery_path=args.recovery_path,
        recovery_identity=signature(cfg, split_records) if args.recovery_path else None,
    )

    if not history:
        raise RuntimeError("Training produced an empty history.")

    save_history_csv(history, exp_paths.results / "history.csv")
    best_metric_name = str(cfg["train"].get("save_metric", "dice"))
    best_metric_mode = str(cfg["train"].get("save_metric_mode", "max")).lower()

    def metric_value(record: Dict[str, Any]) -> float:
        key = f"val/{best_metric_name}"
        if key in record:
            return float(record[key])
        fallback = record.get("val/loss", record.get("train/loss", math.nan))
        return float(fallback)

    best_record = trainer.best_record
    best_epoch = trainer.best_epoch
    best_state_dict = trainer.best_state_dict
    best_optimizer_state = trainer.best_optimizer_state

    if best_record is None or best_epoch is None or best_state_dict is None:
        valid_records = [r for r in history if not math.isnan(metric_value(r))]
        if best_metric_mode == "min":
            best_record = min(valid_records or history, key=metric_value)
        else:
            best_record = max(valid_records or history, key=metric_value)
        best_epoch = history.index(best_record) + 1
        best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_optimizer_state = optimizer.state_dict()

    ckpt_payload = {
        "epoch": best_epoch,
        "state_dict": best_state_dict,
        "optimizer": best_optimizer_state if best_optimizer_state is not None else optimizer.state_dict(),
        "config": cfg,
        "history": history,
        "best_metric": best_metric_name,
        "best_metric_mode": best_metric_mode,
        "best_metric_value": metric_value(best_record),
    }
    torch.save(ckpt_payload, exp_paths.checkpoints / "best.pt")

    last_payload = {
        "epoch": len(history),
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "config": cfg,
        "history": history,
    }
    torch.save(last_payload, exp_paths.checkpoints / "last.pt")

    summary = {
        "model": model_name,
        "dataset": cfg["data"].get("dataset"),
        "device": resolved_device,
        "physical_batch_size": int(cfg["data"].get("batch_size", 1)),
        "gradient_accumulation_steps": int(cfg["train"].get("gradient_accumulation_steps", 1)),
        "effective_batch_size": int(cfg["data"].get("batch_size", 1)) * int(cfg["train"].get("gradient_accumulation_steps", 1)),
        "use_aux_outputs_loss": bool(cfg["train"].get("use_aux_outputs_loss", True)),
        "use_boundary_loss": bool(cfg["train"].get("use_boundary_loss", True)),
        "best_epoch": best_epoch,
        "best_record": best_record,
        "num_train_batches": len(train_loader),
        "num_val_batches": len(val_loader),
    }
    save_json(summary, exp_paths.results / "summary.json")
    logger.info(f"Saved best checkpoint to {exp_paths.checkpoints / 'best.pt'}")
    logger.info(f"Best epoch={best_epoch} metric={metric_value(best_record):.4f}")


if __name__ == "__main__":
    main()
