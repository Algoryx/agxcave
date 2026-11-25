# Robotic arm tutorial

This tutorial walks through creating a standalone AGXCave robotic arm project
with a Franka Panda arm, a cube manipulation scene, task observations, rewards,
terminations, curriculum settings, and the commands needed to train and play a
policy.

![Robotic arm and cube on table](robotic_arm/robotic_arm.png)

## Tutorial path

1. [Project setup](robotic_arm/01_project_setup.md)
2. [SceneCfg](robotic_arm/02_scene_cfg.md)
3. [ActionCfg](robotic_arm/03_action_cfg.md)
4. [CommandsCfg](robotic_arm/04_commands_cfg.md)
5. [ObservationCfg](robotic_arm/05_observations_cfg.md)
6. [RewardCfg](robotic_arm/06_rewards_cfg.md)
7. [TerminationCfg](robotic_arm/07_termination_cfg.md)
8. [CurriculumCfg](robotic_arm/08_curriculum_cfg.md)
9. [Training and play](robotic_arm/09_training_play.md)

## Before you start

Make sure AGXCave is installed and that you can run the `agxcave` CLI. If you
need the base installation steps first, see [Getting started](../guides/getting_started.md).

This tutorial assumes that you are already familiar with basic reinforcement
learning terminology, such as agent, policy, observation, action, reward,
termination, and episode.

The tutorial uses `create-agxcave-project` to generate a standalone AGXCave project
with its own Python package, Gymnasium task registration, environment config
template, and SB3 PPO training config.

Start with [Project setup](robotic_arm/01_project_setup.md).

```{toctree}
:hidden:
:maxdepth: 2

robotic_arm/01_project_setup
robotic_arm/02_scene_cfg
robotic_arm/03_action_cfg
robotic_arm/04_commands_cfg
robotic_arm/05_observations_cfg
robotic_arm/06_rewards_cfg
robotic_arm/07_termination_cfg
robotic_arm/08_curriculum_cfg
robotic_arm/09_training_play
```
