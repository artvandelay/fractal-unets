from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def _binary_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    targets = targets.float()
    intersection = (probs * targets).sum(dim=(1, 2, 3))
    union = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    dice = (2 * intersection + eps) / (union + eps)
    return 1 - dice.mean()


def _multiclass_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    num_classes = logits.shape[1]
    probs = torch.softmax(logits, dim=1)
    targets_oh = F.one_hot(targets.squeeze(1).long(), num_classes=num_classes).permute(0, 3, 1, 2).float()
    intersection = (probs * targets_oh).sum(dim=(0, 2, 3))
    union = probs.sum(dim=(0, 2, 3)) + targets_oh.sum(dim=(0, 2, 3))
    dice = (2 * intersection + eps) / (union + eps)
    return 1 - dice.mean()


def segmentation_loss(
    outputs: torch.Tensor | dict[str, Any],
    targets: torch.Tensor,
    loss_config: dict[str, Any],
) -> torch.Tensor:
    if isinstance(outputs, dict):
        logits = outputs["logits"]
        aux_logits = outputs.get("aux_logits", [])
    else:
        logits = outputs
        aux_logits = []

    if logits.shape[1] == 1:
        ce = F.binary_cross_entropy_with_logits(logits, targets.float())
        dice = _binary_dice_loss(logits, targets)
    else:
        ce = F.cross_entropy(logits, targets.squeeze(1).long())
        dice = _multiclass_dice_loss(logits, targets)

    loss = loss_config.get("ce_weight", 0.5) * ce + loss_config.get("dice_weight", 0.5) * dice

    if aux_logits:
        aux_loss = 0.0
        for aux in aux_logits:
            if aux.shape[1] == 1:
                aux_loss = aux_loss + F.binary_cross_entropy_with_logits(aux, targets.float())
            else:
                aux_loss = aux_loss + F.cross_entropy(aux, targets.squeeze(1).long())
        loss = loss + 0.2 * (aux_loss / len(aux_logits))

    return loss
