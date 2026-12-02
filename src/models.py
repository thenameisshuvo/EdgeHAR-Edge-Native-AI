"""Edge-Native 1D-CNN architectures and physical L1-norm structured channel pruning.

Architectures:
1. EdgeHARNet: Lightweight Depthwise-Separable 1D-CNN with explicit feature-embedding extractor
   (`extract_features`) and compact linear classifier head (`classifier`) enabling <5 KB on-device
   personalisation without updating the convolutional backbone.
2. BaselineCNN: Standard dense 1D-CNN comparator for evaluating depthwise-separable efficiency.

Pruning:
- `physical_structured_prune(model, sparsity)` computes L1 norms of pointwise filter weights and
  constructs a PHYSICALLY NARROWER EdgeHARNet with pruned channels removed (real FLOP, parameter,
  file-size, and edge CPU latency reduction — not masked zeros).
"""

from __future__ import annotations

import copy
from typing import Sequence

import torch
import torch.nn as nn


class DepthwiseSeparableBlock1D(nn.Module):
    """MobileNet-inspired 1D Depthwise-Separable Convolution Block."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5, stride: int = 1) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.depthwise = nn.Conv1d(
            in_ch, in_ch, kernel_size=kernel_size, stride=stride, padding=padding, groups=in_ch, bias=False
        )
        self.bn1 = nn.BatchNorm1d(in_ch)
        self.act1 = nn.ReLU(inplace=True)
        self.pointwise = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.act2 = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.bn1(self.depthwise(x)))
        x = self.act2(self.bn2(self.pointwise(x)))
        return x


class EdgeHARNet(nn.Module):
    """Edge-Native Depthwise-Separable 1D-CNN for wearable HAR + on-device personalisation."""

    def __init__(
        self,
        in_channels: int = 9,
        num_classes: int = 6,
        channels: Sequence[int] = (32, 64, 96, 128),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if len(channels) != 4:
            raise ValueError("EdgeHARNet requires exactly 4 channel widths (stem, block1, block2, block3).")
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.channels = tuple(int(c) for c in channels)
        c0, c1, c2, c3 = self.channels

        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, c0, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(c0),
            nn.ReLU(inplace=True),
        )
        self.block1 = DepthwiseSeparableBlock1D(c0, c1, kernel_size=5, stride=2)
        self.block2 = DepthwiseSeparableBlock1D(c1, c2, kernel_size=5, stride=2)
        self.block3 = DepthwiseSeparableBlock1D(c2, c3, kernel_size=3, stride=2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(c3, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return compact L-dimensional on-device feature embedding (B, c3)."""
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.pool(x).squeeze(-1)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.extract_features(x)
        return self.classifier(self.dropout(feat))


class BaselineCNN(nn.Module):
    """Standard dense 1D-CNN comparator without depthwise-separable factorisation."""

    def __init__(self, in_channels: int = 9, num_classes: int = 6) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 192, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(192),
            nn.ReLU(inplace=True),
            nn.Conv1d(192, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x).squeeze(-1)
        return self.classifier(feat)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _top_l1_indices(weight: torch.Tensor, keep_count: int) -> torch.Tensor:
    """Return sorted indices of output channels with highest L1 norm."""
    norms = weight.detach().abs().reshape(weight.shape[0], -1).sum(dim=1)
    _, top_idx = torch.topk(norms, k=keep_count, largest=True, sorted=True)
    return torch.sort(top_idx).values


def _copy_bn(src: nn.BatchNorm1d, dst: nn.BatchNorm1d, idx: torch.Tensor) -> None:
    with torch.no_grad():
        dst.weight.copy_(src.weight[idx])
        dst.bias.copy_(src.bias[idx])
        dst.running_mean.copy_(src.running_mean[idx])
        dst.running_var.copy_(src.running_var[idx])
        dst.num_batches_tracked.copy_(src.num_batches_tracked)


def physical_structured_prune(
    model: EdgeHARNet,
    sparsity: float,
    min_channels: int = 8,
) -> EdgeHARNet:
    """Physically prune output channels across stem + 3 DS blocks by L1 filter norm.

    Returns a genuinely narrower EdgeHARNet instance with transferred weights ready for
    recovery fine-tuning. Sparsity=0.0 returns an exact deep copy.
    """
    if not (0.0 <= sparsity < 0.9):
        raise ValueError(f"Sparsity must be in [0.0, 0.9), got {sparsity}")
    if sparsity == 0.0:
        return copy.deepcopy(model)

    src = model.cpu().eval()
    new_channels = [max(min_channels, int(round(c * (1.0 - sparsity)))) for c in src.channels]
    pruned = EdgeHARNet(
        in_channels=src.in_channels,
        num_classes=src.num_classes,
        channels=new_channels,
        dropout=src.dropout.p,
    ).cpu()

    with torch.no_grad():
        # 1. Stem Conv + BN
        idx0 = _top_l1_indices(src.stem[0].weight, new_channels[0])
        pruned.stem[0].weight.copy_(src.stem[0].weight[idx0])
        _copy_bn(src.stem[1], pruned.stem[1], idx0)

        # 2. Depthwise-Separable blocks 1, 2, 3
        prev_idx = idx0
        for s_blk, d_blk, k_out in [
            (src.block1, pruned.block1, new_channels[1]),
            (src.block2, pruned.block2, new_channels[2]),
            (src.block3, pruned.block3, new_channels[3]),
        ]:
            # Depthwise channels follow previous output channels 1-to-1
            d_blk.depthwise.weight.copy_(s_blk.depthwise.weight[prev_idx])
            _copy_bn(s_blk.bn1, d_blk.bn1, prev_idx)

            # Pointwise output channels selected by L1 norm on remaining input channels
            pw_sliced = s_blk.pointwise.weight[:, prev_idx, :]
            out_idx = _top_l1_indices(pw_sliced, k_out)
            d_blk.pointwise.weight.copy_(pw_sliced[out_idx])
            _copy_bn(s_blk.bn2, d_blk.bn2, out_idx)
            prev_idx = out_idx

        # 3. Linear classifier head
        pruned.classifier.weight.copy_(src.classifier.weight[:, prev_idx])
        pruned.classifier.bias.copy_(src.classifier.bias)

    return pruned
