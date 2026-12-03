import gymnasium as gym
import numpy as np

env = gym.make("Reacher-v5", render_mode="human")  # "human" opens a window
obs, info = env.reset(seed=0)                        # start an episode

print("Observation shape:", env.observation_space.shape)
print("Action space:", env.action_space)
print("First observation:", obs.round(3))

for step in range(50):
    action = np.array([1.0, 0.0])             # a random action
    obs, reward, terminated, truncated, info = env.step(action)
    distance_cm = np.linalg.norm(obs[-2:]) * 100     # fingertip-to-target length
    print(f"step {step:2d}  action={action.round(2)}  "
          f"reward={reward:.3f}  distance={distance_cm:.1f} cm")
    if terminated or truncated:
        break

env.close()