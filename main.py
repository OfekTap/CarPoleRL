import torch

from src.agent import DQNAgent
from src.enviorment import CartPoleEnv
from src.network import QNetwork


# domain.rddl domain2.rddl 
DOMAIN = "domain.rddl"

NUM_EPISODES = 1000
SEED = 0


def main():
    torch.manual_seed(SEED)
    env = CartPoleEnv(DOMAIN, seed=SEED)
    agent = DQNAgent(env, QNetwork())

    for episode in range(NUM_EPISODES ):
        reward = agent.run_episode(train=True)
        if (episode + 1) % 10 == 0:
            print(f"episode {episode + 1}/{NUM_EPISODES}  reward {reward:.1f}  epsilon {agent.epsilon:.2f}", flush=True)

    env.close()


if __name__ == "__main__":
    main()
