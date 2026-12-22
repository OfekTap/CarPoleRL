from __future__ import annotations

import torch
import torch.nn as nn

from config import StateParams


class QNetwork(nn.Module):
    """2-layer MLP: state -> one Q-value per action."""

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(StateParams.STATE_DIM, StateParams.INNER_DIM),
            nn.ReLU(),
            nn.Linear(StateParams.INNER_DIM, StateParams.ACTION_DIM),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.network(state)

    def copy_weights(self, other: QNetwork) -> None:
        self.load_state_dict(other.state_dict())
