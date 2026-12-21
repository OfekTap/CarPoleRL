from pathlib import Path
import time
import pyRDDLGym
from rddlrepository.archive.gym.CartPole.Discrete.CartPoleViz import CartPoleVisualizer
#if you want to use  local version of the visualizer instead of the one from the rddlrepository package:
#from CartPoleViz import CartPoleVisualizer 

RDDL = Path(__file__).resolve().parent / "rddlbuilds"


# Load the project-local RDDL files directly.
env = pyRDDLGym.make(
	domain=str(RDDL / "domain2.rddl"),
	instance=str(RDDL / "instance1.rddl"),
)

env.set_visualizer(CartPoleVisualizer)

try:
	state, _ = env.reset(seed=0)
	total_reward = 0.0

	for step in range(env.horizon):
		env.render()

		action = env.action_space.sample()  # random baseline: force left or right
		state, reward, terminated, truncated, _ = env.step(action)
		total_reward += reward

		if terminated or truncated:
			break

	print(f"Episode ended after {step + 1} steps")
	print(f"Total reward: {total_reward}")
	print(f"Final state: {state}")

	time.sleep(3) 
	#input("Press Enter to close the visualization...")
finally:
	env.close()

