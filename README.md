# AGXCave

A robotic learning simulation environment built on [**AGX Dynamics**](https://www.algoryx.se/technology/), supporting both robot manipulation and physics-intensive applications. It is particularly well suited to scenarios involving looped mechanism, accurate frictional contact with stick-slip behaviour, and heavy vehicle interaction with deformable terrain, including navigation and earthmoving.

Create a digital twin using the [OpenPLX physical language](https://openplx.org/) to describe objects, mechanisms, robots, and other articulated systems. Then configure tasks, actions, observations, rewards, terminations, curricula, and data workflows in Python that should feel familiar to Isaac Lab users.

Uses [Gymnasium](https://pypi.org/project/gymnasium/), making it easy to connect AGXCave environments to existing RL libraries, custom training loops, or your own algorithms.

Comes with [stable-baselines3](https://pypi.org/project/stable-baselines3/) and is integrated with LeRobot for data collection and Imitation Learning.

![AGXCave Overview](docs/figs/agxcave3.svg)

## AGX Compatibility matrix

AGXCave Version | Recommended AGX Versions
----------------|-------------------------
0.1.30 | 2.50.0.0
0.1.26 - 0.1.29 | 2.42.3.1 - 2.42.3.2
0.1.23 - 0.1.25 | 2.42.3.0
0.1.18 - 0.1.22 | 2.42.2.0
0.1.16 - 0.1.17 | 2.42.1.1
0.1.13 - 0.1.15 | 2.42.1.0
0.1.11 - 0.1.12 | 2.42.0.2
0.1.2 - 0.1.10  | 2.41.3.2

## Pytest on Ubuntu 26.04 with Python 3.14.4

Python 3.14.4 is the current default for Ubuntu 26.04. The now reverted incremental garbage collector cause `pytest` to fail. Python 3.14.5 and later use the restored garbage collector (see the [Python 3.14.5 release notes](https://docs.python.org/3.14/whatsnew/3.14.html#notable-changes-in-3-14-5)). Pin a newer 3.14 patch version to fix the problem:

```bash
# Upgrade uv to support python pin
uv self update
uv python pin 3.14.5
uv sync --extra learn
uv run pytest -n 5 # pytest with 5 parallell workers
```

## Resources

- [Getting started](docs/getting_started.md)
- [Unitree H1 locomotion](docs/tasks/unitree_h1_locomotion.md)
- [Unitree H1 deformable-terrain locomotion](docs/tasks/unitree_h1_locomotion_deformable_terrain.md)
- [Robotic arm tutorial](docs/tutorials/robotic_arm.md)
- [Safe RL training guide](docs/safe_rl.md).
- [Imitation Learning with LeRobot](docs/lerobot_ecosystem.md)
- [Developer Guidelines](docs/developer_guidelines.md)
- [Observation history](docs/observation_history.md)
- [Outline of AGXCave's high-level concepts and architecture](docs/architecture.md)
- [Teleoperation documentation](docs/teleoperation.md)
