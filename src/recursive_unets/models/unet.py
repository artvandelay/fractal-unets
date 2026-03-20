from __future__ import annotations

from typing import Any

import torch
from torch import nn

from recursive_unets.models.blocks import BlockConfig, DoubleConvBlock, UpSampleBlock


def _feature_schedule(base_channels: int, depth: int) -> list[int]:
    return [base_channels * (2 ** idx) for idx in range(depth)]


class UNet(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        in_channels = config["in_channels"]
        out_channels = config["out_channels"]
        depth = config["depth"]
        features = _feature_schedule(config["base_channels"], depth)
        block_cfg = BlockConfig(
            norm=config["norm"],
            activation=config["activation"],
            residual=config.get("residual", True),
        )

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoders = nn.ModuleList()
        current_channels = in_channels
        for feature_channels in features:
            self.encoders.append(
                DoubleConvBlock(
                    in_channels=current_channels,
                    out_channels=feature_channels,
                    norm=block_cfg.norm,
                    activation=block_cfg.activation,
                    residual=block_cfg.residual,
                )
            )
            current_channels = feature_channels

        bottleneck_channels = features[-1] * 2
        self.bottleneck = DoubleConvBlock(
            in_channels=features[-1],
            out_channels=bottleneck_channels,
            norm=block_cfg.norm,
            activation=block_cfg.activation,
            residual=block_cfg.residual,
        )

        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        decoder_in_channels = bottleneck_channels
        for skip_channels in reversed(features):
            self.upconvs.append(
                UpSampleBlock(
                    in_channels=decoder_in_channels,
                    out_channels=skip_channels,
                    mode=config["upsample_mode"],
                )
            )
            self.decoders.append(
                DoubleConvBlock(
                    in_channels=skip_channels * 2,
                    out_channels=skip_channels,
                    norm=block_cfg.norm,
                    activation=block_cfg.activation,
                    residual=block_cfg.residual,
                )
            )
            decoder_in_channels = skip_channels

        self.head = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: list[torch.Tensor] = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)

        for upsample, decoder, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            x = upsample(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = torch.nn.functional.interpolate(
                    x,
                    size=skip.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            x = torch.cat([skip, x], dim=1)
            x = decoder(x)

        return self.head(x)
