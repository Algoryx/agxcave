# AGXCave

A robotic learning simulation environment built on [**AGX Dynamics**](https://www.algoryx.se/technology/), supporting both robot manipulation and physics-intensive applications. It is particularly well suited to scenarios involving looped mechanism, accurate frictional contact with stick-slip behaviour, and heavy vehicle interaction with deformable terrain, including navigation and earthmoving.

Create a digital twin using the [OpenPLX physical language](https://openplx.org/) to describe objects, mechanisms, robots, and other articulated systems. Then configure tasks, actions, observations, rewards, terminations, curricula, and data workflows in Python that should feel familiar to Isaac Lab users.

Uses [Gymnasium](https://pypi.org/project/gymnasium/), making it easy to connect AGXCave environments to existing RL libraries, custom training loops, or your own algorithms.

Comes with [stable-baselines3](https://pypi.org/project/stable-baselines3/) and is integrated with LeRobot for data collection and Imitation Learning.

![AGXCave Overview](docs/figs/agxcave3.svg)

## AGX Compatibility matrix

AGXCave Version | Recommended AGX Version
----------------|------------------------
0.1.13 -        | 2.42.1.0
0.1.11 - 0.1.12 | 2.42.0.2
0.1.2 - 0.1.10  | 2.41.3.2

## Resources

- [Getting started](docs/getting_started.md)
- [Robotic arm tutorial](docs/tutorials/robotic_arm.md)
- [Safe RL training guide](docs/safe_rl.md).
- [Developer Guidelines](docs/developer_guidelines.md)

## Git LFS assets

Some assets are tracked with [Git LFS](https://git-lfs.com/) rather than regular Git. With Git LFS installed, Git stores lightweight pointer files instead of the full assets, while Git LFS fetches the large files from separate storage. Without Git LFS, AGXCave's other code, tasks, and assets continue to work; only features that use LFS-tracked assets are unavailable.

First, install Git LFS using your operating system's package manager or the instructions at [git-lfs.com](https://git-lfs.com/).
Then configure Git LFS for your user account (normally required only once per user account):
```bash
git lfs install
```

For a new clone, the LFS files are normally fetched automatically.
If not, or to fetch the assets for an existing checkout, run:
```bash
git lfs pull
```
