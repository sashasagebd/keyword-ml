"""Trainable models: the from-scratch CNN and the linear head on frozen wav2vec2 features."""
from __future__ import annotations

import torch
from torch import nn

N_CLASSES = 35


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class Standardize(nn.Module):
    """Fixed (non-trainable) input normalisation from training-subset statistics."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.register_buffer("mean", mean.float())
        self.register_buffer("std", std.float().clamp_min(1e-5))

    def forward(self, x):
        return (x - self.mean) / self.std


class BatchNorm2d(nn.BatchNorm2d):
    """Identical to nn.BatchNorm2d. On ROCm (AMD) it skips MIOpen for batch norm only,
    because MIOpen 3.5 (ROCm 7.2.1 on Windows) fails to compile its batch-norm training
    kernel for gfx1200 (RX 9060 XT) and hangs. PyTorch's native kernel computes the same
    thing, and convolutions still use MIOpen. No effect on CUDA or CPU."""

    def forward(self, x):
        if torch.version.hip is not None and x.is_cuda:
            with torch.backends.cudnn.flags(enabled=False):
                return super().forward(x)
        return super().forward(x)


def _block(c_in, c_out, pool):
    layers = [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), BatchNorm2d(c_out), nn.ReLU(inplace=True)]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return layers


class KWSCNN(nn.Module):
    """~245K-parameter CNN on (B, 40, 101) log-mel input."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor, n_classes: int = N_CLASSES,
                 channels=(32, 64, 128, 128), dropout: float = 0.2):
        super().__init__()
        self.norm = Standardize(mean, std)
        layers, c_in = [], 1
        for i, c in enumerate(channels):
            layers += _block(c_in, c, pool=i < len(channels) - 1)
            c_in = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(c_in, n_classes))

    def forward(self, x):  # x: (B, 40, 101)
        return self.head(self.features(self.norm(x).unsqueeze(1)))


class LinearHead(nn.Module):
    """Linear classifier on cached (B, 13, 768) wav2vec2 layer means.

    layer="weighted": learn a softmax mix over the 13 layers (13 extra params, as in SUPERB).
    layer=int: use that single layer.
    """

    def __init__(self, mean: torch.Tensor, std: torch.Tensor, layer="weighted",
                 n_layers: int = 13, dim: int = 768, n_classes: int = N_CLASSES):
        super().__init__()
        self.layer = layer
        self.norm = Standardize(mean, std)  # per-layer, per-dim stats: shape (13, 768)
        if layer == "weighted":
            self.layer_logits = nn.Parameter(torch.zeros(n_layers))
        self.fc = nn.Linear(dim, n_classes)

    def forward(self, x):  # x: (B, 13, 768)
        x = self.norm(x)
        if self.layer == "weighted":
            x = torch.einsum("l,bld->bd", self.layer_logits.softmax(0), x)
        else:
            x = x[:, int(self.layer)]
        return self.fc(x)

    def layer_weights(self):
        if self.layer == "weighted":
            return self.layer_logits.detach().softmax(0).cpu().tolist()
        return None
