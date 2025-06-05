import argparse
import agxcave.agxtasks
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
import gymnasium as gym

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, required=True, help="Name of the gym environment (e.g., RobotPush-v1)")
parser.add_argument("--episodes", type=int, default=5, help="Number of episodes to run")
args = parser.parse_args()

cfg = parse_env_cfg(
    args.task,
    device="cpu",
    headless=False,
    render_mode="human"
)

env = gym.make(args.task, cfg=cfg)

for ep in range(args.episodes):
    obs, info = env.reset()
    done = False
    total_reward = 0.0

    while not done:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated

    print(f"Episode {ep + 1} finished. Total reward: {total_reward}")

env.close()
