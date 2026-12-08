# AGXCave Tutorial for the WARA Robotics Challenge 2026

This tutorial explains how to set up AGXCave for the WARA Robotics Challenge 2026. You can use AGXCave to collect simulated robot data and train agents to control the ABB GoFa robot.

## 1. Install AGX Dynamics

AGXCave requires AGX Dynamics.

1. Download and install AGX Dynamics by following the guide on the [download page](https://www.algoryx.se/download/).
2. Before installing, check the [AGXCave compatibility matrix](../../../README.md) to determine which AGX Dynamics version is recommended for the version of AGXCave you are using.

## 2. Set Up AGXCave

Follow the [AGXCave Installation Guide](../../../docs/getting_started.md) to install AGXCave and create the required Python virtual environment.

> **Linux and CUDA:** LeRobot 0.7.0 uses CUDA 13 PyTorch wheels from PyPI by default, requiring NVIDIA driver 580.65 or newer. For older drivers, follow the CUDA 12 alternative in the [LeRobot Installation Guide](https://huggingface.co/docs/lerobot/installation#pytorch-cuda-variant-linux-only). With `uv sync`, configure the alternative PyTorch index and sources in your project and regenerate its lockfile; preinstalling different wheels alone does not update the locked dependencies.


Once AGX Dynamics and AGXCave are installed, you are ready to:

- Run the WARA Robotics Challenge simulation.
- Control the ABB GoFa robot in simulation.
- Collect demonstrations and simulated data.
- Train an agent using the collected data.
- Evaluate the trained agent in AGXCave.

## 3. Run a Simulation
A template for a WARA scene with one ABB GoFa robot in a Volvo workshop can be found in [`config/wara_task_cfg.py`](config/wara_task_cfg.py).

To open it and joint-wise teleoperate the GoFa with your keyboard, run
```bash
python scripts/teleoperation_agent.py \
    --task agxcave/Wara-Challenge-Joint-Space-v0 \
    --device keyboard
```

For joint-space control, the increase/decrease pairs for joints 1 through 6
are **1/2**, **3/4**, **5/6**, **7/8**, **U/I**, and **J/K**. Press **O** to
toggle the gripper. In agxRender, use these keys without modifiers.
Alt+digit changes the thread count, and Shift+O can export the scene.

You can also control it in task space / end effector space. To try this using a gamepad, run:
```bash
python scripts/teleoperation_agent.py \
    --task agxcave/Wara-Challenge-Task-Space-v0 \
    --device joystick
```

For keyboard task-space control, use `--device keyboard` with the same task and press **Y** to toggle the gripper.

### 3a. Understand the WARA Scene Configuration

The WARA simulation scene is defined in [`config/wara_task_cfg.py`](config/wara_task_cfg.py). The `WaraChallengeSceneCfg` class configures the robot, objects, cameras, contact properties, and visual elements that make up the scene.

The main components are:

* **`robot`** — Defines the ABB GoFa robot.
* **`table`** — A static box representing the work surface.
* **`part_a`** — A loose Volvo part that the robot can manipulate. The properties of the rigid body is defined in the [OpenPLX](https://openplx.org/) file that is referenced in the config.
* **`<foo>_cm`**, — Define contact materials between the objects in the scene. These configurations control properties such as friction and restitution.
* **`fixed_camera_above`** — An overhead RGB camera, looking down with image up roughly along +X.
* **`wrist_mounted_camera`** — An RGB camera attached above the gripper, pointed roughly at the robot's end-effector frame.
Each camera's placement and resolution are configured using `CameraSensorCfg`.
* **`scene_decorator`** — Configures visual elements such as the skybox and other scene decoration.

### 3b. Environment Configuration

The other classes in the file configure the remaining parts of the environment. 

* **`ObservationsCfg`** defines the observations available to the agent, such as camera images, robot state, and object position. These observations, together with the corresponding actions, are recorded when collecting a dataset and are later used to train the agent.
* **`EventsCfg`** defines events that modify the environment at reset.
* **`RewardsCfg`** defines the reward terms used when training a reinforcement learning agent. For imitation learning, rewards are not used, but this configuration is still required by the environment.
* **`WaraBasicEnvCfg`** ties all these components together and configures the environment that owns and manages the simulation.

**`WaraJointSpaceActionEnv`** and **`WaraTaskSpaceActionEnv`**   define the final environments which are registered to the [task registry](__init__.py). Both inherit from **`WaraBasicEnvCfg`**, but configure different action spaces for controlling the robot: joint-space control and task-space control, respectively.


### 3c. Customizing the Scene

To create your own variation of the WARA challenge task, modify or extend `WaraChallengeSceneCfg`. To customize the
single-part lifting task, use `LiftPartSceneCfg` in [`config/lift_part_easy_cfg.py`](config/lift_part_easy_cfg.py).
For example, you can:

* Change an asset's `init_state` to modify its initial pose.
* Change the dimensions, appearance, or physical properties of an object.
* Add additional objects or cameras.
* Change camera placement or resolution.
* Adjust contact-material parameters such as friction and restitution.


## 5. Train a Policy with LeRobot

To collect simulated data and train a policy, follow the [AgxCave LeRobot guide](../../../docs/lerobot_ecosystem.md).

## 6. Train a Reinforcement Learning policy

An easy single-part lifting task is defined in [`lift_part_easy_cfg.py`](config/lift_part_easy_cfg.py). The goal is for
the robot to pick up a Volvo part and hold it at a specified position above the table.

You can train an RL policy using environment-state observations by running:

```bash
uv run agxcave train agxcave/Wara-Lift-Part-Easy-Policy-v0 --headless --render-interval 0
```

`agxcave/Wara-Lift-Part-Easy-Policy-v0` is defined with the single observation group `policy`, which is necessary for
the Stable-Baselines3 training pipeline.

For more information on training Reinforcement-learning policies within AgxCave, see [getting_started.md](../../../docs/getting_started.md).

The `agxcave/Wara-Lift-Part-Easy-Joint-Space-v0` environment provides the same task with camera, robot-state, and
environment-state observations. it can be used to collect LeRobot training data from the part-lifting task.
