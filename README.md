# AGXCave

A simulation environment for robotic manipulation tasks, heavy machines, etc using the high fidelity [**AGX Dynamics**](https://www.algoryx.se/technology/) physics engine.

Create a digital twin using the [OpenPLX physical language](https://openplx.org/) and configure learning - tasks, commands, actions, observations, rewards, terminations, curriculum etc - using python configuration files (recognizable for Isaac Lab users).

Uses [Gymnasium](https://pypi.org/project/gymnasium/) as learning algorithms to environments API.
Comes with [stable-baselines3](https://pypi.org/project/stable-baselines3/) and you can add your own algorithms or other custimizations.

![AGXCave Overview](docs/figs/agxcave3.svg)

## AGX Compatibility matrix

AGXCave Version | Recommended AGX Version
----------------|------------------------
0.1.11 -        | 2.42.0.2
0.1.2 - 0.1.10  | 2.41.3.2

## Resources

- [Getting started](docs/getting_started.md)
- [Robotic arm tutorial](docs/tutorials/robotic_arm.md)
- [Safe RL training guide](docs/safe_rl.md).
- [Developer Guidelines](docs/developer_guidelines.md)
