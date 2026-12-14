"""Network definition shared by training and inference."""
from __future__ import annotations

import timm
import torch.nn as nn


def build_model(arch: str, pretrained: bool = False, drop_rate: float = 0.3, drop_path_rate: float = 0.1) -> nn.Module:
    """timm backbone with a single-logit head; sigmoid(logit) = probability the face is fake."""
    return timm.create_model(
        arch, pretrained=pretrained, num_classes=1, drop_rate=drop_rate, drop_path_rate=drop_path_rate
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
