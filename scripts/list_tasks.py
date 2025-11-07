# Viktor Wiberg | viktor.wiberg@algoryx.com

def main():
    import gymnasium as gym
    gym_envs = set(gym.registry.keys())

    import agxcave.agxtasks  # pylint: disable=wrong-import-position, unused-import
    all_envs = set(gym.registry.keys())

    print("\nRegistered AGXCave tasks:\n")
    for key in sorted(all_envs - gym_envs):
        print(f"  - {key}")

if __name__ == "__main__":
    main()
