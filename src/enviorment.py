from __future__ import annotations

from pathlib import Path

import numpy as np
import pyRDDLGym
import torch

from config import STATE_KEYS, EnviormentParams

RDDL = Path(__file__).resolve().parent.parent / "rddlbuilds"


class CartPoleEnv:
    """CartPole with tensor states and action indices 0, 1, 2 (force -1, 0, 1)."""

    def __init__(self, domain: str, instance: str = "instance1.rddl", seed: int = 0):
        self.env = pyRDDLGym.make(domain=str(RDDL / domain), instance=str(RDDL / instance))
        self.rng = np.random.default_rng(seed)

    def reset(self) -> torch.Tensor:
        """Start a new episode from a random state and return that state."""
        self._randomize_start_state()
        state, _ = self.env.reset()
        return self._to_tensor(state)

    def _randomize_start_state(self) -> None:
        """Pick the values the next env.reset() starts from (RDDL files only allow fixed ones)."""
        limit = EnviormentParams.INIT_RANGE
        start_state = self.env.sampler.init_values
        for key in STATE_KEYS:
            start_state[key] = self.rng.uniform(-limit, limit)

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, bool]:
        """Returns next_state, reward, terminated, truncated."""
        state, reward, terminated, truncated, _ = self.env.step({"force-side": action - 1})
        return self._to_tensor(state), float(reward), bool(terminated), bool(truncated)

    def close(self) -> None:
        self.env.close()

    @staticmethod
    def _to_tensor(state: dict) -> torch.Tensor:
        return torch.tensor([float(state[key]) for key in STATE_KEYS], dtype=torch.float32)
