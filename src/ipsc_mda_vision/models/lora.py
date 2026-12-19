"""Low-Rank Adaptation (LoRA) layers for IFM physics fine-tuning and GMP weight freezing."""

from __future__ import annotations

import hashlib
import math
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Low-rank adapter wrapping an existing `nn.Linear` layer."""

    def __init__(self, base: nn.Linear, rank: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        self.base = base
        self.rank = rank
        self.scaling = alpha / max(rank, 1)

        for param in self.base.parameters():
            param.requires_grad = False

        self.lora_a = nn.Parameter(torch.empty((rank, base.in_features)))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, rank)))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scaling
        return base_out + delta


class LoRAConv2d(nn.Module):
    """Low-rank adapter wrapping a spatial `nn.Conv2d` layer."""

    def __init__(self, base: nn.Conv2d, rank: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        self.base = base
        self.rank = rank
        self.scaling = alpha / max(rank, 1)

        for param in self.base.parameters():
            param.requires_grad = False

        self.lora_down = nn.Conv2d(
            base.in_channels,
            rank,
            kernel_size=base.kernel_size,
            stride=base.stride,
            padding=base.padding,
            dilation=base.dilation,
            groups=1,
            bias=False,
        )
        self.lora_up = nn.Conv2d(rank, base.out_channels, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_up(self.lora_down(x)) * self.scaling


def inject_ifm_lora(
    module: nn.Module,
    rank: int = 4,
    alpha: float = 8.0,
    target_names: Iterable[str] | None = None,
) -> int:
    """Recursively attach IFM LoRA adapters to Linear/Conv2d layers inside `module`.

    Returns:
        Number of layers wrapped with LoRA adapters.
    """
    wrapped = 0
    allowed = set(target_names) if target_names is not None else None

    for name, child in list(module.named_children()):
        if isinstance(child, (LoRALinear, LoRAConv2d)):
            continue
        if isinstance(child, nn.Linear) and (allowed is None or name in allowed):
            setattr(module, name, LoRALinear(child, rank=rank, alpha=alpha))
            wrapped += 1
        elif isinstance(child, nn.Conv2d) and child.groups == 1 and (allowed is None or name in allowed):
            setattr(module, name, LoRAConv2d(child, rank=rank, alpha=alpha))
            wrapped += 1
        else:
            wrapped += inject_ifm_lora(child, rank=rank, alpha=alpha, target_names=allowed)
    return wrapped


def compute_model_sha256(model: nn.Module) -> str:
    """Compute a deterministic SHA-256 digest of all model parameters and buffers for GMP provenance."""
    hasher = hashlib.sha256()
    state = model.state_dict()
    for key in sorted(state.keys()):
        hasher.update(key.encode("utf-8"))
        tensor_cpu = state[key].detach().cpu().contiguous()
        hasher.update(tensor_cpu.numpy().tobytes())
    return hasher.hexdigest()


def freeze_model_for_gmp(model: nn.Module) -> str:
    """Freeze all weights and switch to eval mode for 21 CFR 211.22(c) / GMP deployment.

    Continuously self-updating ('online learning') models are prohibited in GMP production;
    frozen models must be validated and version-locked under formal change control.
    """
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return compute_model_sha256(model)
