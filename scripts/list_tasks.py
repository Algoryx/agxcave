import gymnasium as gym
gym_envs = set(gym.registry.keys())

# This will probably not work with cli tool if it anywhere imports agxtask
# So the registry already is populated when we get here?
import agxcave.agxtasks  # pylint: disable=wrong-import-position, unused-import
all_envs = set(gym.registry.keys())

def main():
    all_envs = set(gym.registry.keys())

    print("\nRegistered AGXCave tasks:\n")
    for key in sorted(all_envs - gym_envs):
        print(f"  - {key}")

if __name__ == "__main__":
    main()
