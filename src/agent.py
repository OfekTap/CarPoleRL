from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from config import DQNParams, StateParams
from src.enviorment import CartPoleEnv
from src.network import QNetwork
from src.replay_buffer import ReplayBuffer


class DQNAgent:
    def __init__(self, env: CartPoleEnv, model: QNetwork):
        self.env = env
        self.epsilon = DQNParams.EPSILON_START
        self.q_network = model
        self.target_network = QNetwork()
        self.target_network.copy_weights(self.q_network)
        self.buffer = ReplayBuffer(DQNParams.BUFFER_SIZE)

    def sample_action(self, explore: bool = True) -> int:
        """Epsilon-greedy action for the current state; explore=False is pure exploitation."""
        if explore:
            if torch.rand(1).item() < self.epsilon:
                return torch.randint(StateParams.ACTION_DIM, (1,)).item()
        with torch.no_grad():
            return self.q_network(self.state).argmax().item()

    