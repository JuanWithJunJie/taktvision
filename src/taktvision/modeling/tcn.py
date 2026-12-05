"""Dilated Residual 1D Temporal Convolutional Network (ActionTCN) with Attention Pooling.

Designed for low-latency manufacturing action recognition on 252-dim hand kinematics
sequences: (batch, seq_len=48, feature_dim=252) -> (batch, num_classes).
"""

from __future__ import annotations

from collections.abc import Sequence

try:
    import torch
    import torch.nn as nn
except ImportError as exc:  # pragma: no cover - optional heavy extra
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None


def _require_torch() -> None:
    if torch is None or nn is None:
        raise ImportError(
            "PyTorch is required for ActionTCN training/inference. "
            "Install with: pip install -e '.[vision]'"
        ) from _TORCH_IMPORT_ERROR


if nn is not None:

    class DilatedResidualBlock(nn.Module):
        """Two-layer dilated depthwise-friendly 1D conv block with residual skip."""

        def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
            super().__init__()
            pad = (kernel_size - 1) * dilation // 2
            self.net = nn.Sequential(
                nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
                nn.BatchNorm1d(channels),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
                nn.BatchNorm1d(channels),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.net(x)


    class TemporalAttentionPool(nn.Module):
        """Learnable attention weighting across temporal frames."""

        def __init__(self, channels: int) -> None:
            super().__init__()
            self.score = nn.Sequential(
                nn.Linear(channels, channels // 2),
                nn.Tanh(),
                nn.Linear(channels // 2, 1),
            )

        def forward(self, x_ct: torch.Tensor) -> torch.Tensor:
            # x_ct: (B, C, T) -> transpose to (B, T, C)
            x_tc = x_ct.transpose(1, 2)
            weights = torch.softmax(self.score(x_tc), dim=1)  # (B, T, 1)
            return (x_tc * weights).sum(dim=1)  # (B, C)


    class ActionTCN(nn.Module):
        """Original dilated residual 1D-TCN + Temporal Attention classifier."""

        def __init__(
            self,
            input_dim: int = 252,
            hidden_channels: int = 128,
            num_classes: int = 5,
            dilations: Sequence[int] = (1, 2, 4, 8),
            kernel_size: int = 3,
            dropout: float = 0.25,
        ) -> None:
            super().__init__()
            self.input_proj = nn.Sequential(
                nn.Conv1d(input_dim, hidden_channels, kernel_size=1),
                nn.BatchNorm1d(hidden_channels),
                nn.GELU(),
            )
            self.blocks = nn.Sequential(
                *[
                    DilatedResidualBlock(
                        channels=hidden_channels,
                        kernel_size=kernel_size,
                        dilation=d,
                        dropout=dropout,
                    )
                    for d in dilations
                ]
            )
            self.pool = TemporalAttentionPool(hidden_channels)
            self.head = nn.Sequential(
                nn.LayerNorm(hidden_channels),
                nn.Dropout(dropout),
                nn.Linear(hidden_channels, num_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (B, T, D) -> (B, D, T)
            h = self.input_proj(x.transpose(1, 2))
            h = self.blocks(h)
            pooled = self.pool(h)
            return self.head(pooled)

else:

    class ActionTCN:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs) -> None:
            _require_torch()
