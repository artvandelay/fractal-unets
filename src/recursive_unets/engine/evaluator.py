from __future__ import annotations

from typing import Any

import torch

from recursive_unets.losses import segmentation_loss
from recursive_unets.metrics.segmentation import (
    SegmentationMetricState,
    dice_from_state,
    iou_from_state,
    segmentation_stats,
)


def _extract_logits(outputs: torch.Tensor | dict[str, Any]) -> torch.Tensor:
    if isinstance(outputs, dict):
        return outputs["logits"]
    return outputs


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


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    loss_config: dict[str, Any],
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    batches = 0
    metric_state: SegmentationMetricState | None = None

    for batch in loader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        outputs = model(images)
        logits = _extract_logits(outputs)
        loss = segmentation_loss(outputs, masks, loss_config)
        total_loss += float(loss.item())
        batches += 1

        batch_state = segmentation_stats(logits.detach(), masks.detach())
        metric_state = _accumulate_state(metric_state, batch_state)

    if metric_state is None:
        raise RuntimeError("Validation loader produced no batches.")

    return {
        "loss": total_loss / max(1, batches),
        "dice": dice_from_state(metric_state),
        "iou": iou_from_state(metric_state),
    }
