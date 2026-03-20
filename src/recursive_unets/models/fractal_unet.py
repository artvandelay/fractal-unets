from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from recursive_unets.models.blocks import BlockConfig, DoubleConvBlock, FractalBlock, UpSampleBlock


def _feature_schedule(base_channels: int, depth: int) -> list[int]:
    return [base_channels * (2 ** idx) for idx in range(depth)]


class FractalUNet(nn.Module):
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
        order = config.get("fractal_order", 3)
        scope = config.get("fractal_scope", "decoder_only")
        self.deep_supervision = config.get("deep_supervision", False)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoders = nn.ModuleList()
        current_channels = in_channels
        for feature_channels in features:
            use_fractal = scope == "full"
            self.encoders.append(
                self._make_block(
                    use_fractal=use_fractal,
                    in_channels=current_channels,
                    out_channels=feature_channels,
                    block_cfg=block_cfg,
                    config=config,
                    order=order,
                )
            )
            current_channels = feature_channels

        bottleneck_in = features[-1]
        bottleneck_out = features[-1] * 2
        self.bottleneck = self._make_block(
            use_fractal=True,
            in_channels=bottleneck_in,
            out_channels=bottleneck_out,
            block_cfg=block_cfg,
            config=config,
            order=order,
        )

        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        decoder_in_channels = bottleneck_out
        for skip_channels in reversed(features):
            self.upconvs.append(
                UpSampleBlock(
                    in_channels=decoder_in_channels,
                    out_channels=skip_channels,
                    mode=config["upsample_mode"],
                )
            )
            self.decoders.append(
                self._make_block(
                    use_fractal=True,
                    in_channels=skip_channels * 2,
                    out_channels=skip_channels,
                    block_cfg=block_cfg,
                    config=config,
                    order=order,
                )
            )
            decoder_in_channels = skip_channels

        self.head = nn.Conv2d(features[0], out_channels, kernel_size=1)

        if self.deep_supervision:
            supervision_channels = [features[0], features[1]] if len(features) > 1 else [features[0]]
            self.aux_heads = nn.ModuleList(
                [nn.Conv2d(channels, out_channels, kernel_size=1) for channels in supervision_channels]
            )
        else:
            self.aux_heads = nn.ModuleList()

    def _make_block(
        self,
        use_fractal: bool,
        in_channels: int,
        out_channels: int,
        block_cfg: BlockConfig,
        config: dict[str, Any],
        order: int,
    ) -> nn.Module:
        if use_fractal:
            return FractalBlock(
                in_channels=in_channels,
                out_channels=out_channels,
                order=order,
                norm=block_cfg.norm,
                activation=block_cfg.activation,
                merge_op=config["merge_op"],
                shared_weights=config.get("shared_weights", False),
                path_drop=config.get("path_drop", 0.0),
                residual=block_cfg.residual,
            )
        return DoubleConvBlock(
            in_channels=in_channels,
            out_channels=out_channels,
            norm=block_cfg.norm,
            activation=block_cfg.activation,
            residual=block_cfg.residual,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor | dict[str, list[torch.Tensor] | torch.Tensor]:
        skips: list[torch.Tensor] = []
        decoder_features: list[torch.Tensor] = []

        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)

        for upsample, decoder, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            x = upsample(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([skip, x], dim=1)
            x = decoder(x)
            decoder_features.append(x)

        logits = self.head(x)
        if not self.deep_supervision:
            return logits

        aux_logits: list[torch.Tensor] = []
        for aux_head, feature in zip(self.aux_heads, decoder_features[-2:][::-1]):
            aux = aux_head(feature)
            aux = F.interpolate(aux, size=logits.shape[-2:], mode="bilinear", align_corners=False)
            aux_logits.append(aux)

        return {"logits": logits, "aux_logits": aux_logits}
