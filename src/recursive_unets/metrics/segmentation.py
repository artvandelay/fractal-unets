from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SegmentationMetricState:
    intersection: torch.Tensor
    prediction_sum: torch.Tensor
    target_sum: torch.Tensor
    union: torch.Tensor


def _safe_div(numerator: torch.Tensor, denominator: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return numerator / denominator.clamp_min(eps)


def logits_to_predictions(logits: torch.Tensor) -> torch.Tensor:
    if logits.shape[1] == 1:
        return (torch.sigmoid(logits) > 0.5).long()
    return torch.argmax(logits, dim=1, keepdim=True)


def _binary_stats(logits: torch.Tensor, targets: torch.Tensor) -> SegmentationMetricState:
    preds = logits_to_predictions(logits).float()
    targets = targets.float()
    intersection = (preds * targets).sum()
    pred_sum = preds.sum()
    target_sum = targets.sum()
    union = ((preds + targets) > 0).float().sum()
    return SegmentationMetricState(intersection, pred_sum, target_sum, union)


def _multiclass_stats(logits: torch.Tensor, targets: torch.Tensor) -> SegmentationMetricState:
    num_classes = logits.shape[1]
    preds = logits_to_predictions(logits).squeeze(1)
    targets = targets.squeeze(1).long()
    intersections = []
    pred_sums = []
    target_sums = []
    unions = []
    for class_idx in range(num_classes):
        pred_mask = (preds == class_idx).float()
        target_mask = (targets == class_idx).float()
        intersections.append((pred_mask * target_mask).sum())
        pred_sums.append(pred_mask.sum())
        target_sums.append(target_mask.sum())
        unions.append(((pred_mask + target_mask) > 0).float().sum())

    return SegmentationMetricState(
        intersection=torch.stack(intersections),
        prediction_sum=torch.stack(pred_sums),
        target_sum=torch.stack(target_sums),
        union=torch.stack(unions),
    )


def segmentation_stats(logits: torch.Tensor, targets: torch.Tensor) -> SegmentationMetricState:
    if logits.shape[1] == 1:
        return _binary_stats(logits, targets)
    return _multiclass_stats(logits, targets)


def dice_from_state(state: SegmentationMetricState) -> float:
    dice = _safe_div(2 * state.intersection, state.prediction_sum + state.target_sum)
    return float(dice.mean().item())


def iou_from_state(state: SegmentationMetricState) -> float:
    iou = _safe_div(state.intersection, state.union)
    return float(iou.mean().item())
