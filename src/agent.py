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
        self.updates_num = 0
        self.optimizer = torch.optim.SGD(self.q_network.parameters(), lr=0.001)

    def sample_action(self, explore: bool = True) -> int:
        """Epsilon-greedy action for the current state; explore=False is pure exploitation."""
        if explore:
            if torch.rand(1).item() < self.epsilon:
                return torch.randint(StateParams.ACTION_DIM, (1,)).item()
        with torch.no_grad():
            return self.q_network(self.state).argmax().item()

    def learn(self) -> None:
        """One minibatch update, copying Q into the target network every C updates."""
        states, actions, rewards, next_states, terminated = self.buffer.sample(DQNParams.BATCH_SIZE)

        q_values = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target_network(next_states).max(dim=1).values
            targets = rewards + DQNParams.GAMMA * (1 - terminated) * next_q

        loss = ((targets - q_values) ** 2).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.updates_num += 1
        if self.updates_num % DQNParams.TARGET_UPDATE_FREQ == 0:
            self.target_network.copy_weights(self.q_network)