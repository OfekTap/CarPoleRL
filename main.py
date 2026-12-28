from pathlib import Path

import numpy as np
import torch

from config import ResultsParams
from src.agent import DQNAgent
from src.enviorment import CartPoleEnv
from src.network import QNetwork


# domain.rddl domain2.rddl 
DOMAIN = "domain.rddl"

NUM_EPISODES = 10000
SEED = 0


def save_results(name: str, episodes, mean, std) -> Path:
    """Store the evaluation curve as a CSV (episode,mean,std) for plotting.py."""
    ResultsParams.RESULTS_DIR.mkdir(exist_ok=True)
    path = ResultsParams.RESULTS_DIR / f"{name}.csv"
    rows = np.array([episodes, mean, std]).T
    np.savetxt(path, rows, delimiter=",", header="episode,mean,std", comments="")
    return path


def main():
    torch.manual_seed(SEED)
    env = CartPoleEnv(DOMAIN, seed=SEED)
    agent = DQNAgent(env, QNetwork())

    eval_episodes, means, stds = [], [], []
    for episode in range(1, NUM_EPISODES + 1):
        agent.run_episode(train=True)
        if episode % ResultsParams.EVAL_EVERY == 0:
            rewards = [agent.run_episode(train=False) for _ in range(ResultsParams.EVAL_EPISODES)]
            eval_episodes.append(episode)
            means.append(np.mean(rewards))
            stds.append(np.std(rewards))
            save_results(Path(DOMAIN).stem, eval_episodes, means, stds)
            print(f"episode {episode}/{NUM_EPISODES}  eval {means[-1]:.1f} +/- {stds[-1]:.1f}", flush=True)

    env.close()


if __name__ == "__main__":
    main()
