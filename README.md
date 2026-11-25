# AGXCave

Robot learning and simulation built on [AGX Dynamics](https://www.algoryx.se/technology/).

AGXCave supports manipulation, locomotion, and heavy-vehicle tasks. It is
particularly suited to applications involving closed-loop mechanisms, frictional
contact with stick-slip behavior, and interaction with deformable terrain.

Describe physical systems in [OpenPLX](https://openplx.org/), configure tasks in
Python, and connect them to reinforcement learning and imitation learning workflows.
The configuration model follows patterns familiar to Isaac Lab users.

[Documentation](docs/index.md) · [Getting started](docs/guides/getting_started.md) ·
[Create a task](docs/tutorials/robotic_arm.md)

![AGXCave overview](docs/figs/agxcave3.svg)

## Capabilities

- **Physics-based tasks:** AGX Dynamics simulation and reusable OpenPLX assets.
- **Configurable environments:** compose scenes, actions, observations, rewards,
  terminations, and curricula in Python.
- **Reinforcement learning:** Gymnasium environments with Stable-Baselines3 integration.
- **Imitation learning:** LeRobot workflows for demonstration collection, training,
  and policy playback.
- **Interactive tools:** teleoperation, pretrained-policy playback, and video recording.

## Examples

Explore [Franka cube lifting](docs/tasks/franka_cube_lift.md),
[Unitree H1 locomotion](docs/tasks/unitree_h1_locomotion.md), and
[excavator rock capturing](docs/tasks/rock_capturing.md) in the
[task catalogue](docs/tasks/index.md).

## Requirements

AGXCave requires a compatible, licensed AGX Dynamics installation and matching
Python bindings. See [Getting started](docs/guides/getting_started.md) for installation
and a first run, or [Use AGXCave in your own project](docs/guides/external_projects.md)
to add it as a dependency. Setup workarounds are documented under
[troubleshooting](docs/guides/troubleshooting.md).

## AGX Compatibility matrix


AGXCave Version | Recommended AGX Versions
----------------|-------------------------
0.1.26 - 0.1.27 | 2.42.3.1
0.1.23 - 0.1.25 | 2.42.3.0
0.1.18 - 0.1.22 | 2.42.2.0
0.1.16 - 0.1.17 | 2.42.1.1
0.1.13 - 0.1.15 | 2.42.1.0
0.1.11 - 0.1.12 | 2.42.0.2
0.1.2 - 0.1.10  | 2.41.3.2


## Contributing and support

See [Contributing](CONTRIBUTING.md) for the contribution process. Use repository
issues for bug reports and feature requests. Changes between releases are listed
in the [release history](releaselog.md).

## License

AGXCave is distributed under the [BSD-3-Clause license](LICENSE).
AGX Dynamics requires a separate license. Third-party notices are listed in [NOTICE](NOTICE).
