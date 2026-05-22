"""LeNet-5 (LeCun et al., 1998) adapted for 1×28×28 MNIST inputs.

Architecture (with explicit shapes):
    input          : [B, 1, 28, 28]
    conv1 (1->6,5) : [B, 6, 24, 24]   ->  ReLU  ->  MaxPool(2)  -> [B, 6, 12, 12]
    conv2 (6->16,5): [B, 16,  8,  8]  ->  ReLU  ->  MaxPool(2)  -> [B, 16,  4,  4]
    flatten        : [B, 256]
    fc1 (256->120) :  ReLU
    fc2 (120-> 84) :  ReLU
    fc3 ( 84-> 10) :  logits

This particular choice of kernel sizes (no padding, kernel=5) follows the
classic LeNet specification and yields 256-d features after flattening, which
keeps the model compact (~44k parameters) — a good fit for FL on MNIST.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class LeNet(nn.Module):
    """Classic LeNet-5 for MNIST."""

    def __init__(self, num_classes: int = 10, in_channels: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 6, kernel_size=5)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.pool = nn.MaxPool2d(2, 2)

        # 16 channels * 4 * 4 = 256 after two valid-convs + two 2x2 pools on 28x28.
        self.fc1 = nn.Linear(16 * 4 * 4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:                          # noqa: D401
        x = self.pool(F.relu(self.conv1(x)))   # [B, 6, 12, 12]
        x = self.pool(F.relu(self.conv2(x)))   # [B, 16, 4, 4]
        x = torch.flatten(x, 1)                # [B, 256]
        x = F.relu(self.fc1(x))                # [B, 120]
        x = F.relu(self.fc2(x))                # [B, 84]
        x = self.fc3(x)                        # [B, num_classes]
        return x


def build_model(cfg_model: Dict) -> nn.Module:
    """Factory: returns the requested model from a YAML model config block."""
    name = cfg_model.get("name", "lenet").lower()
    if name == "lenet":
        return LeNet(num_classes=int(cfg_model.get("num_classes", 10)),
                     in_channels=int(cfg_model.get("in_channels", 1)))
    raise ValueError(f"Unknown model name: {name!r}")


__all__ = ["LeNet", "build_model"]
