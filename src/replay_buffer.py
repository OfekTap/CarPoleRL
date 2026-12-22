from __future__ import annotations

import torch


class ReplayBuffer:
    """Fixed-size memory of transitions; the oldest are dropped first."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.memory = []

    def __len__(self) -> int:
        return len(self.memory)

    def push(
        self,
        state: torch.Tensor,
        action: int,
        reward: float,
        next_state: torch.Tensor,
        terminated: bool,
    ) -> None:
        self.memory.append((
            state, torch.tensor(action), torch.tensor(reward), next_state, torch.tensor(float(terminated))
        ))
        if len(self.memory) > self.capacity:
            self.memory.pop(0)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, ...]:
        """Random minibatch: states, actions, rewards, next_states, terminated."""
        indices = torch.randint(len(self.memory), (batch_size,)).tolist()
        batch = [self.memory[i] for i in indices]
        return tuple(torch.stack(column) for column in zip(*batch))
