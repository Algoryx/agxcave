![AGX Cave overview](docs/figs/tasks_overview_landscape.svg)

---

<!-- Edited by Henrik from a fork. -->

# AGX Cave

Robot learning powered by accurate physics.

AGX Cave is a framework for robot learning built on [AGX Dynamics](https://www.algoryx.se/agx-dynamics/), whose simulation of deformable terrain, frictional contact with stick-slip behavior, and closed-loop mechanisms supports learning in complex settings.

From excavators working in soil to robotic arms handling objects and legged robots walking over deformable terrain, AGX Cave provides tools for reinforcement and imitation learning. Workflows cover policy training and evaluation, teleoperation, and demonstration collection, with integrations for Stable-Baselines3 and LeRobot.

Bundled tasks and pretrained policies provide starting points for experimentation. Custom machines and environments are modeled in [OpenPLX](https://openplx.org/), with learning tasks configured in Python.

[Getting started](docs/guides/getting_started.md) ·
[Documentation](docs/README.md) ·
[Create a task](docs/tutorials/robotic_arm.md) ·
[Task catalogue](docs/tasks/catalogue.md)


## Capabilities

- **Physics:** AGX Dynamics simulation of deformable terrain, accurate frictional
  contact with stick-slip behavior, and closed-loop mechanisms.
- **Task design:** Reusable OpenPLX assets and Python configuration for scenes,
  actions, observations, rewards, and episode termination.
- **Sensors:** Cameras, lidar, IMUs, contact sensors, and terrain height scanners.
- **Learning:** Reinforcement learning with
  [Stable-Baselines3 (SB3)](docs/guides/stable_baselines3.md) and imitation
  learning with [LeRobot](docs/guides/lerobot.md), including demonstration
  collection and [policy playback](docs/guides/playback.md).
- **Interaction and recording:** Keyboard and joystick
  [teleoperation](docs/guides/teleoperation.md), plus
  [simulation video recording](docs/guides/playback.md).


## How it works

AGX Cave organizes robot learning around configurable tasks. Each task combines
a simulation scene with actions, observations, rewards, and termination
conditions, and exposes a Gymnasium interface for training and policy playback.
The architecture below shows how assets, managers, and learning workflows fit
together.

Task configuration follows patterns familiar to Isaac Lab users. See the
[architecture guide](docs/concepts/architecture.md) for details.

![AGX Cave architecture](docs/figs/agxcave_architecture.svg)

## Requirements

- A compatible, licensed AGX Dynamics installation; see the matrix below.
- Python **3.12 or newer**, matching the Python bindings in your AGX installation.
- Git LFS for large assets, including bundled policies.

The setup guide targets Linux, primarily Ubuntu 24.04. See
[Getting started](docs/guides/getting_started.md) for installation and a first run,
or [Use AGX Cave in your own project](docs/guides/external_projects.md) to add it as
a dependency. Setup workarounds are documented under
[troubleshooting](docs/guides/troubleshooting.md).

## AGX Dynamics compatibility

AGX Cave Version | Recommended AGX Versions
----------------|-------------------------
0.1.30 | 2.50.0.0

<details>
<summary>Previous versions</summary>

AGX Cave Version | Recommended AGX Versions
----------------|-------------------------
0.1.26 - 0.1.29 | 2.42.3.1 - 2.42.3.2
0.1.23 - 0.1.25 | 2.42.3.0
0.1.18 - 0.1.22 | 2.42.2.0
0.1.16 - 0.1.17 | 2.42.1.1
0.1.13 - 0.1.15 | 2.42.1.0
0.1.11 - 0.1.12 | 2.42.0.2
0.1.2 - 0.1.10  | 2.41.3.2

</details>

> **Note**: AGX Cave 0.1.20+ requires Python 3.12 or newer. AGX installers with Python 3.10
bindings, including the Ubuntu 22.04 installer, are incompatible.

## Contributing and support

See [Contributing](CONTRIBUTING.md) for the contribution process. Use repository
issues for bug reports and feature requests. Changes between releases are listed
in the [release history](releaselog.md).

## Citation

If you use AGX Cave in your work, please cite [our paper](https://arxiv.org/abs/2612.15111):

```bibtex
@misc{agxcave,
    author = {Karam Daaboul and Viktor Wiberg and Erik Wallin and Daniel Lindmark and Anna Johansson and Nikolaos Iakovidis and Gerhard Neumann and Martin Servin},
    title = {{AGX Cave}: A Physics-Based Learning Framework for Autonomous Heavy Machinery and Mobile Robots},
    year = {2026},
    eprint = {2612.15111},
    archivePrefix = {arXiv},
    url = {https://arxiv.org/abs/2612.15111},
}
```

## License

AGX Cave is distributed under the [BSD-3-Clause license](LICENSE).
AGX Dynamics requires a separate license. Third-party notices are listed in [NOTICE](NOTICE).
