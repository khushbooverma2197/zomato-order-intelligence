"""PyTorch MLP challenger for the cancellation-risk task (Part B Stage 3)."""
import torch
from torch import nn


class CancelMLP(nn.Module):
    """in -> Linear(64) -> BN -> ReLU -> Linear(32) -> BN -> ReLU -> Linear(1) (logit)."""

    def __init__(self, n_in: int):
        super().__init__()
        self.fc1 = nn.Linear(n_in, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)
        self.act = nn.ReLU()
        for layer in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.fc1(x)))
        x = self.act(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(-1)


def formula_param_count(n_in: int) -> int:
    linear = (n_in * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1)
    batchnorm = 2 * 64 + 2 * 32  # scale (gamma) and shift (beta) per unit
    return linear + batchnorm
