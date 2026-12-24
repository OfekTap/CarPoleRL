from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from config import DQNParams, StateParams, TrainingParams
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
        self.steps_num = 0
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

    def update_epsilon(self) -> None:
        """Lower epsilon linearly from EPSILON_START to EPSILON_END, then keep it there."""
        progress = min(self.steps_num / DQNParams.EPSILON_DECAY_STEPS, 1.0)
        self.epsilon = DQNParams.EPSILON_START + progress * (DQNParams.EPSILON_END - DQNParams.EPSILON_START)

    def run_episode(self, train: bool = True) -> float:
        """Play one episode and return its total reward. Explores and learns only if train=True."""
        self.state = self.env.reset()
        total_reward = 0.0
        done = False
        while not done:
            action = self.sample_action(explore=train)
            next_state, reward, terminated, truncated = self.env.step(action)

            if train:
                self.buffer.push(self.state, action, reward, next_state, terminated)
                self.steps_num += 1
                self.update_epsilon()
                if self.steps_num % TrainingParams.LEARNING_FREQ == 0 and len(self.buffer) >= DQNParams.BATCH_SIZE:
                    self.learn()

            self.state = next_state
            total_reward += reward
            done = terminated or truncated
        return total_reward
