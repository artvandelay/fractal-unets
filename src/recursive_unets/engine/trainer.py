from __future__ import annotations

from copy import deepcopy
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
from tqdm import tqdm

from recursive_unets.data.pets import build_pet_dataloaders
from recursive_unets.engine.evaluator import evaluate
from recursive_unets.losses import segmentation_loss
from recursive_unets.metrics.segmentation import (
    SegmentationMetricState,
    dice_from_state,
    iou_from_state,
    segmentation_stats,
)
from recursive_unets.models.fractal_unet import FractalUNet
from recursive_unets.models.unet import UNet
from recursive_unets.utils.config import load_config
from recursive_unets.utils.device import resolve_device
from recursive_unets.utils.io import append_jsonl, create_run_directory, write_json, write_yaml
from recursive_unets.utils.seed import set_seed


def _accumulate_state(
    current: SegmentationMetricState | None,
    new_state: SegmentationMetricState,
) -> SegmentationMetricState:
    if current is None:
        return new_state
    return SegmentationMetricState(
        intersection=current.intersection + new_state.intersection,
        prediction_sum=current.prediction_sum + new_state.prediction_sum,
        target_sum=current.target_sum + new_state.target_sum,
        union=current.union + new_state.union,
    )


def _extract_logits(outputs: torch.Tensor | dict[str, Any]) -> torch.Tensor:
    if isinstance(outputs, dict):
        return outputs["logits"]
    return outputs


def _instantiate_model(model_config: dict[str, Any]) -> nn.Module:
    if model_config["name"] == "unet":
        return UNet(model_config)
    if model_config["name"] == "fractal_unet":
        return FractalUNet(model_config)
    raise ValueError(f"Unsupported model: {model_config['name']}")


def build_model(config: dict[str, Any], num_classes: int) -> nn.Module:
    model_config = dict(config["model"])
    model_config["out_channels"] = num_classes
    return _instantiate_model(model_config)


def build_optimizer(model: nn.Module, config: dict[str, Any]) -> torch.optim.Optimizer:
    opt_cfg = config["train"]["optimizer"]
    if opt_cfg["name"] == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=opt_cfg["lr"],
            weight_decay=opt_cfg.get("weight_decay", 0.0),
        )
    raise ValueError(f"Unsupported optimizer: {opt_cfg['name']}")


def build_scheduler(optimizer: torch.optim.Optimizer, config: dict[str, Any]) -> Any:
    sched_cfg = config["train"]["scheduler"]
    if sched_cfg["name"] == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config["train"]["epochs"],
            eta_min=sched_cfg.get("min_lr", 0.0),
        )
    if sched_cfg["name"] == "none":
        return None
    raise ValueError(f"Unsupported scheduler: {sched_cfg['name']}")


def count_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def _parameter_count_for_model_config(model_config: dict[str, Any], num_classes: int) -> int:
    candidate = dict(model_config)
    candidate["out_channels"] = num_classes
    model = _instantiate_model(candidate)
    return count_parameters(model)


def maybe_match_model_capacity(config: dict[str, Any], num_classes: int) -> dict[str, Any]:
    match_cfg = config["model"].get("parameter_matching", {})
    if not match_cfg.get("enabled", False):
        return config

    updated = deepcopy(config)
    model_cfg = updated["model"]
    match_cfg = model_cfg["parameter_matching"]

    target_params = match_cfg.get("target_params")
    reference_config_path = match_cfg.get("reference_config")
    if target_params is None and reference_config_path:
        reference_config = load_config(reference_config_path)
        reference_model = dict(reference_config["model"])
        reference_override = match_cfg.get("reference_model_overrides", {})
        reference_model.update(reference_override)
        target_params = _parameter_count_for_model_config(reference_model, num_classes=num_classes)

    if target_params is None:
        raise ValueError("Parameter matching requires target_params or reference_config.")

    search_min = int(match_cfg.get("search_min_base_channels", 4))
    search_max = int(match_cfg.get("search_max_base_channels", 128))
    best_base_channels = model_cfg["base_channels"]
    best_params = _parameter_count_for_model_config(model_cfg, num_classes=num_classes)
    best_error = abs(best_params - target_params)
    cache: dict[int, int] = {}

    def param_count_at(base_channels: int) -> int:
        if base_channels not in cache:
            candidate_config = dict(model_cfg)
            candidate_config["base_channels"] = base_channels
            cache[base_channels] = _parameter_count_for_model_config(
                candidate_config,
                num_classes=num_classes,
            )
        return cache[base_channels]

    lo = search_min
    hi = search_max
    while lo <= hi:
        mid = (lo + hi) // 2
        params = param_count_at(mid)
        error = abs(params - target_params)
        if error < best_error:
            best_error = error
            best_base_channels = mid
            best_params = params
        if params < target_params:
            lo = mid + 1
        elif params > target_params:
            hi = mid - 1
        else:
            break

    local_min = max(search_min, best_base_channels - 2)
    local_max = min(search_max, best_base_channels + 2)
    for base_channels in range(local_min, local_max + 1):
        params = param_count_at(base_channels)
        error = abs(params - target_params)
        if error < best_error:
            best_error = error
            best_base_channels = base_channels
            best_params = params

    model_cfg["base_channels"] = best_base_channels
    match_cfg["resolved_target_params"] = int(target_params)
    match_cfg["matched_params"] = int(best_params)
    match_cfg["matched_param_gap"] = int(best_params - target_params)
    match_cfg["matched_base_channels"] = int(best_base_channels)
    return updated


def observed_memory_mb(device: torch.device) -> float | None:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    if device.type == "mps" and hasattr(torch.mps, "current_allocated_memory"):
        return torch.mps.current_allocated_memory() / (1024 ** 2)
    return None


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    best_metric: float,
    config: dict[str, Any],
) -> None:
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch,
            "best_metric": best_metric,
            "config": config,
        },
        path,
    )


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    config: dict[str, Any],
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    batches = 0
    metric_state: SegmentationMetricState | None = None
    grad_accum_steps = config["train"].get("grad_accumulation_steps", 1)
    loss_cfg = config["train"]["loss"]

    optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(tqdm(loader, desc="train", leave=False), start=1):
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        outputs = model(images)
        logits = _extract_logits(outputs)
        raw_loss = segmentation_loss(outputs, masks, loss_cfg)
        loss = raw_loss / grad_accum_steps
        loss.backward()

        if step % grad_accum_steps == 0 or step == len(loader):
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += float(raw_loss.item())
        batches += 1

        batch_state = segmentation_stats(logits.detach(), masks.detach())
        metric_state = _accumulate_state(metric_state, batch_state)

    if metric_state is None:
        raise RuntimeError("Training loader produced no batches.")

    return {
        "loss": total_loss / max(1, batches),
        "dice": dice_from_state(metric_state),
        "iou": iou_from_state(metric_state),
    }


def train_experiment(config: dict[str, Any]) -> dict[str, Any]:
    set_seed(config["seed"])
    device = resolve_device(config["device"])
    data_bundle = build_pet_dataloaders(config, seed=config["seed"])
    resolved_config = maybe_match_model_capacity(config, num_classes=data_bundle.num_classes)
    run_dir = create_run_directory(resolved_config["run"]["root_dir"], resolved_config["experiment_name"])
    write_yaml(run_dir / "resolved_config.yaml", resolved_config)

    model = build_model(resolved_config, num_classes=data_bundle.num_classes).to(device)
    optimizer = build_optimizer(model, resolved_config)
    scheduler = build_scheduler(optimizer, resolved_config)
    monitor = resolved_config["run"]["monitor"]
    monitor_mode = resolved_config["run"].get("monitor_mode", "max")
    best_metric = float("-inf") if monitor_mode == "max" else float("inf")
    best_epoch = 0
    best_snapshot: dict[str, float] = {}
    patience_counter = 0
    start_time = time.perf_counter()
    epoch_times: list[float] = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, resolved_config["train"]["epochs"] + 1):
        epoch_start = time.perf_counter()
        train_metrics = train_one_epoch(model, data_bundle.train_loader, optimizer, device, resolved_config)
        val_metrics = evaluate(model, data_bundle.val_loader, device, resolved_config["train"]["loss"])
        epoch_seconds = time.perf_counter() - epoch_start
        epoch_times.append(epoch_seconds)
        current_metric = val_metrics[monitor.removeprefix("val_")]

        if scheduler is not None:
            scheduler.step()

        metrics_row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_dice": train_metrics["dice"],
            "train_iou": train_metrics["iou"],
            "val_loss": val_metrics["loss"],
            "val_dice": val_metrics["dice"],
            "val_iou": val_metrics["iou"],
            "lr": optimizer.param_groups[0]["lr"],
            "epoch_seconds": epoch_seconds,
        }
        append_jsonl(run_dir / "logs" / "metrics.jsonl", metrics_row)

        improved = (
            current_metric > best_metric if monitor_mode == "max" else current_metric < best_metric
        )
        if improved:
            best_metric = current_metric
            best_epoch = epoch
            best_snapshot = {
                "best_val_loss": val_metrics["loss"],
                "best_val_dice": val_metrics["dice"],
                "best_val_iou": val_metrics["iou"],
            }
            patience_counter = 0
            save_checkpoint(
                run_dir / "checkpoints" / "best.pt",
                model,
                optimizer,
                scheduler,
                epoch,
                best_metric,
                resolved_config,
            )
        else:
            patience_counter += 1

        if epoch % resolved_config["run"].get("save_every", 5) == 0:
            save_checkpoint(
                run_dir / "checkpoints" / f"epoch_{epoch:03d}.pt",
                model,
                optimizer,
                scheduler,
                epoch,
                best_metric,
                resolved_config,
            )

        save_checkpoint(
            run_dir / "checkpoints" / "last.pt",
            model,
            optimizer,
            scheduler,
            epoch,
            best_metric,
            resolved_config,
        )

        early_cfg = resolved_config["train"].get("early_stopping", {})
        if early_cfg.get("enabled", False) and patience_counter >= early_cfg.get("patience", 5):
            break

    elapsed_seconds = time.perf_counter() - start_time
    summary = {
        "experiment_name": resolved_config["experiment_name"],
        "model_name": resolved_config["model"]["name"],
        "device": str(device),
        "seed": resolved_config["seed"],
        "best_epoch": best_epoch,
        "best_metric": best_metric,
        "monitor": monitor,
        "epochs_completed": epoch,
        "elapsed_seconds": elapsed_seconds,
        "mean_epoch_seconds": sum(epoch_times) / max(1, len(epoch_times)),
        "parameter_count": count_parameters(model),
        "observed_memory_mb": observed_memory_mb(device),
        "run_dir": str(run_dir),
        "base_channels": resolved_config["model"]["base_channels"],
    }
    if resolved_config["model"].get("parameter_matching", {}).get("enabled", False):
        summary.update(
            {
                "matched_target_params": resolved_config["model"]["parameter_matching"].get(
                    "resolved_target_params"
                ),
                "matched_param_gap": resolved_config["model"]["parameter_matching"].get(
                    "matched_param_gap"
                ),
            }
        )
    summary.update(best_snapshot)
    write_json(run_dir / "summaries" / "results.json", summary)
    return summary
