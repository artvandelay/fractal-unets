from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


def make_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "silu":
        return nn.SiLU(inplace=True)
    if name == "gelu":
        return nn.GELU()
    raise ValueError(f"Unsupported activation: {name}")


def make_norm(name: str, channels: int) -> nn.Module:
    name = name.lower()
    if name == "batch":
        return nn.BatchNorm2d(channels)
    if name == "instance":
        return nn.InstanceNorm2d(channels, affine=True)
    if name == "group":
        groups = min(8, channels)
        while channels % groups != 0 and groups > 1:
            groups -= 1
        return nn.GroupNorm(groups, channels)
    raise ValueError(f"Unsupported norm: {name}")


class ConvNormAct(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        norm: str,
        activation: str,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=False),
            make_norm(norm, out_channels),
            make_activation(activation),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DoubleConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        norm: str,
        activation: str,
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.conv1 = ConvNormAct(in_channels, out_channels, norm=norm, activation=activation)
        self.conv2 = ConvNormAct(out_channels, out_channels, norm=norm, activation=activation)
        self.use_residual = residual
        self.shortcut = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
            if residual and in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv2(self.conv1(x))
        if self.use_residual:
            out = out + self.shortcut(x)
        return out


class MergeOp(nn.Module):
    def __init__(self, channels: int, merge_op: str) -> None:
        super().__init__()
        self.merge_op = merge_op
        if merge_op == "concat_1x1":
            self.proj = nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False)
        elif merge_op in {"sum", "mean"}:
            self.proj = None
        else:
            raise ValueError(f"Unsupported merge_op: {merge_op}")

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        if self.merge_op == "sum":
            return left + right
        if self.merge_op == "mean":
            return 0.5 * (left + right)
        return self.proj(torch.cat([left, right], dim=1))


class RecursiveFractalCore(nn.Module):
    def __init__(
        self,
        channels: int,
        order: int,
        norm: str,
        activation: str,
        merge_op: str,
        shared_weights: bool,
        path_drop: float,
    ) -> None:
        super().__init__()
        self.order = order
        self.path_drop = path_drop
        if order == 1:
            self.base = DoubleConvBlock(
                in_channels=channels,
                out_channels=channels,
                norm=norm,
                activation=activation,
                residual=True,
            )
            return

        self.short_branch = DoubleConvBlock(
            in_channels=channels,
            out_channels=channels,
            norm=norm,
            activation=activation,
            residual=True,
        )
        self.long_branch_a = RecursiveFractalCore(
            channels=channels,
            order=order - 1,
            norm=norm,
            activation=activation,
            merge_op=merge_op,
            shared_weights=shared_weights,
            path_drop=path_drop,
        )
        self.long_branch_b = (
            self.long_branch_a
            if shared_weights
            else RecursiveFractalCore(
                channels=channels,
                order=order - 1,
                norm=norm,
                activation=activation,
                merge_op=merge_op,
                shared_weights=shared_weights,
                path_drop=path_drop,
            )
        )
        self.merge = MergeOp(channels=channels, merge_op=merge_op)

    def _maybe_drop(self, left: torch.Tensor, right: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.training or self.path_drop <= 0 or self.order == 1:
            return left, right

        device = left.device
        drop_mask = torch.rand(2, device=device) < self.path_drop
        if bool(drop_mask.all()):
            drop_mask[torch.randint(0, 2, (1,), device=device)] = False

        if bool(drop_mask[0]):
            left = torch.zeros_like(left)
        if bool(drop_mask[1]):
            right = torch.zeros_like(right)
        return left, right

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.order == 1:
            return self.base(x)

        short = self.short_branch(x)
        long = self.long_branch_b(self.long_branch_a(x))
        short, long = self._maybe_drop(short, long)
        return self.merge(short, long)


class FractalBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        order: int,
        norm: str,
        activation: str,
        merge_op: str,
        shared_weights: bool = False,
        path_drop: float = 0.0,
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.in_proj = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.core = RecursiveFractalCore(
            channels=out_channels,
            order=order,
            norm=norm,
            activation=activation,
            merge_op=merge_op,
            shared_weights=shared_weights,
            path_drop=path_drop,
        )
        self.use_residual = residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_proj = self.in_proj(x)
        out = self.core(x_proj)
        if self.use_residual:
            out = out + x_proj
        return out


class UpSampleBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, mode: str) -> None:
        super().__init__()
        if mode == "transpose":
            self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        elif mode == "bilinear":
            self.up = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            )
        else:
            raise ValueError(f"Unsupported upsample mode: {mode}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(x)


@dataclass(frozen=True)
class BlockConfig:
    norm: str
    activation: str
    residual: bool
