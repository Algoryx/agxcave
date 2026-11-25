![AGXCave overview](docs/figs/tasks_overview_landscape.svg)
<!-- ![AGXCave overview](docs/figs/agxcave_architecture.svg) -->
---

# AGXCave

Robot learning built on [AGX Dynamics](https://www.algoryx.se/technology/).

AGXCave lets you describe physical systems in [OpenPLX](https://openplx.org/),
configure tasks in Python, and connect them to reinforcement and imitation learning
workflows. Its configuration model follows patterns familiar to Isaac Lab users.

It supports a range of robotics applications, including manipulation, locomotion, and heavy vehicles. It is particularly suited to systems where accurate modeling of closed-loop mechanisms, frictional contact with stick-slip behavior, and vehicle interaction with deformable terrain is important.

[Documentation](docs/index.md) · [Getting started](docs/guides/getting_started.md) ·
[Create a task](docs/tutorials/robotic_arm.md)


## Capabilities

- **Simulation:** AGX Dynamics and reusable OpenPLX assets.
- **Environments:** Configurable scenes, actions, observations, rewards, and more.
- **Learning:** Reinforcement learning with Stable-Baselines3 and imitation learning
  with LeRobot.
- **Tools:** Teleoperation, policy playback, and video recording.

![AGXCave overview](docs/figs/agxcave_architecture.svg)

## Examples

Explore [Franka cube lifting](docs/tasks/catalogue.md#lift-cube-franka-v0),
[Unitree H1 locomotion](docs/tasks/unitree_h1_locomotion.md), and
[excavator rock capturing](docs/tasks/catalogue.md#rock-capturing-v0) in the
[task catalogue](docs/tasks/catalogue.md).

## Requirements

AGXCave requires a compatible, licensed AGX Dynamics installation. See [Getting started](docs/guides/getting_started.md) for installation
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
