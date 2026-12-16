from pathlib import Path
import pyRDDLGym


RDDL = Path(__file__).resolve().parent / "rddlbuilds"

# Load the project-local RDDL files directly.
env = pyRDDLGym.make(
	domain=str(RDDL / "domain.rddl"),
	instance=str(RDDL / "instance1.rddl"),
)

try:
	state, _ = env.reset(seed=0)
	total_reward = 0.0

	for step in range(env.horizon):
		action = env.action_space.sample()  # random baseline: force left or right
		state, reward, terminated, truncated, _ = env.step(action)
		total_reward += reward

		if terminated or truncated:
			break

	print(f"Episode ended after {step + 1} steps")
	print(f"Total reward: {total_reward}")
	print(f"Final state: {state}")
finally:
	env.close()

