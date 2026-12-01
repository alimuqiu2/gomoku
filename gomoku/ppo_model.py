"""Independent convolutional Actor and Critic used by Gomoku PPO."""

from __future__ import annotations

import torch
from torch import nn


class LayerNorm2d(nn.Module):
    """Apply LayerNorm over channels independently at every board cell."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm1 = LayerNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = LayerNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.activation = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv1(self.activation(self.norm1(x)))
        y = self.conv2(self.activation(self.norm2(y)))
        return x + y


class GomokuBackbone(nn.Module):
    def __init__(self, input_channels: int = 20) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(input_channels, 64, 3, padding=1),
            LayerNorm2d(64),
            nn.SiLU(),
        )
        self.stage1 = nn.Sequential(ResidualBlock(64), ResidualBlock(64))
        self.transition1 = nn.Sequential(
            nn.Conv2d(64, 128, 1), LayerNorm2d(128), nn.SiLU()
        )
        self.stage2 = nn.Sequential(
            ResidualBlock(128), ResidualBlock(128), ResidualBlock(128)
        )
        self.transition2 = nn.Sequential(
            nn.Conv2d(128, 64, 1), LayerNorm2d(64), nn.SiLU()
        )
        self.stage3 = nn.Sequential(ResidualBlock(64), ResidualBlock(64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage1(self.stem(x))
        x = self.stage2(self.transition1(x))
        return self.stage3(self.transition2(x))


class GomokuActor(nn.Module):
    def __init__(self, input_channels: int = 20) -> None:
        super().__init__()
        self.backbone = GomokuBackbone(input_channels)
        self.head = nn.Sequential(
            nn.Conv2d(64, 32, 1),
            LayerNorm2d(32),
            nn.SiLU(),
            nn.Conv2d(32, 1, 1),
        )

    def forward(
        self, observations: torch.Tensor, legal_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        logits = self.head(self.backbone(observations)).flatten(1)
        if legal_mask is not None:
            logits = logits.masked_fill(~legal_mask.flatten(1), -torch.inf)
        return logits


class GomokuCritic(nn.Module):
    def __init__(self, input_channels: int = 20) -> None:
        super().__init__()
        self.backbone = GomokuBackbone(input_channels)
        self.spatial_head = nn.Sequential(
            nn.Conv2d(64, 32, 1), LayerNorm2d(32), nn.SiLU()
        )
        self.value_head = nn.Sequential(
            nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1)
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        x = self.spatial_head(self.backbone(observations))
        pooled = torch.cat((x.mean((-2, -1)), x.amax((-2, -1))), dim=1)
        return self.value_head(pooled).squeeze(1)


def trainable_parameter_count(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)
