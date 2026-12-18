# AGX Cave Tutorial for the WARA Robotics Challenge 2026

This tutorial explains how to set up AGX Cave for the WARA Robotics Challenge 2026. You can use AGX Cave to collect simulated robot data and train agents to control the ABB GoFa robot.

## 1. Install AGX Dynamics

AGX Cave requires AGX Dynamics.

1. Download and install AGX Dynamics by following the guide on the [download page](https://www.algoryx.se/download/).
2. Before installing, check the [AGX Cave compatibility matrix](../../../README.md) to determine which AGX Dynamics version is recommended for the version of AGX Cave you are using.

## 2. Set Up AGX Cave

Follow the [AGX Cave Installation Guide](../../../docs/guides/getting_started.md) to install AGX Cave and create the required Python virtual environment.

> **Linux and CUDA:** LeRobot 0.7.0 uses CUDA 13 PyTorch wheels from PyPI by default, requiring NVIDIA driver 580.65 or newer. For older drivers, follow the CUDA 12 alternative in the [LeRobot Installation Guide](https://huggingface.co/docs/lerobot/installation#pytorch-cuda-variant-linux-only). With `uv sync`, configure the alternative PyTorch index and sources in your project and regenerate its lockfile; preinstalling different wheels alone does not update the locked dependencies.


Once AGX Dynamics and AGX Cave are installed, you are ready to:

- Run the WARA Robotics Challenge simulation.
- Control the ABB GoFa robot in simulation.
- Collect demonstrations and simulated data.
- Train an agent using the collected data.
- Evaluate the trained agent in AGX Cave.

## 3. Run a Simulation
A template for a WARA scene with one ABB GoFa robot in a Volvo workshop can be found in [`config/wara_task_cfg.py`](config/wara_task_cfg.py).

To open it and joint-wise teleoperate the GoFa with your keyboard, run
```bash
python scripts/teleoperation_agent.py \
    --task agxcave/Wara-Challenge-Joint-Space-v1 \
    --device keyboard
```

For joint-space control, the increase/decrease pairs for joints 1 through 6
are **1/2**, **3/4**, **5/6**, **7/8**, **U/I**, and **J/K**. Press **O** to
toggle the gripper. In agxRender, use these keys without modifiers.
Alt+digit changes the thread count, and Shift+O can export the scene.

You can also control it in task space / end effector space. To try this using a gamepad, run:
```bash
python scripts/teleoperation_agent.py \
    --task agxcave/Wara-Challenge-Task-Space-v1 \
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
* **`fixed_camera_above`** — A SICK PLB-522 looking down at the work area, with image up roughly along world +X. [`SickCamera.openplx`](../../agxenvs/assets/wara_assets/cameras/SickCamera.openplx)
* **`wrist_mounted_camera`** — An RGB camera based on the RealSense D405 mounted above the gripper, pointed roughly at the robot's end-effector frame. [`D405Camera.openplx`](../../agxenvs/assets/wara_assets/cameras/D405Camera.openplx)
* **`scene_decorator`** — Configures visual elements such as the skybox and other scene decoration.

Each camera uses `OpenPLXCameraCfg` to load an OpenPLX camera model. The camera looks along its `anchor` frame's +X axis with +Z up.

The overhead camera captures images at 10 FPS to match the physical camera, while the task takes actions at 50 Hz.
With `hold_last_frame=True`, the camera reuses the latest overhead image between captures.
In a LeRobot dataset recorded at 50 Hz, the same overhead image typically appears in five consecutive samples. The wrist camera image and robot state can change at every step.

### 3b. Environment Configuration

The other classes in the file configure the remaining parts of the environment. 

* **`VisualObservationsCfg`** defines the observations available to the agent, such as camera images, robot state, and object position. These observations, together with the corresponding actions, are recorded when collecting a dataset and are later used to train the agent.
* **`EventsCfg`** defines events that modify the environment at reset.
* **`RewardsCfg`** defines the reward terms used when training a reinforcement learning agent. For imitation learning, rewards are not used, but this configuration is still required by the environment.
* **`WaraBasicEnvCfg`** ties all these components together and configures the environment that owns and manages the simulation.

**`WaraJointSpaceActionEnv`** and **`WaraTaskSpaceActionEnv`**   define the final environments which are registered to the [task registry](__init__.py). Both inherit from **`WaraBasicEnvCfg`**, but configure different action spaces for controlling the robot: joint-space control and task-space control, respectively.


### 3c. Customizing the Scene

To create your own variation of the WARA challenge task, modify or extend `WaraChallengeSceneCfg` in
[`config/wara_task_cfg.py`](config/wara_task_cfg.py).
For example, you can:

* Change an asset's `init_state` to modify its initial pose.
* Change the dimensions, appearance, or physical properties of an object.
* Add additional objects or cameras.
* Change camera placement in `OpenPLXCameraCfg.anchor`. Set the resolution in each OpenPLX model using `logic.sensor.horizontal_resolution` and `logic.sensor.vertical_resolution`.
  The overhead camera inherits its field of view from the PLB-522 optics. The wrist camera uses `fov_vertical` and enables the viewer preview on `logic.output`.
* Adjust contact-material parameters such as friction and restitution.


## 5. Train a Policy with LeRobot

To collect simulated data and train a policy, follow the [AGX Cave LeRobot guide](../../../docs/guides/lerobot.md).

## 6. Train a Reinforcement Learning policy

The WARA Challenge task is defined in [`config/wara_task_cfg.py`](config/wara_task_cfg.py). Its rewards encourage
the robot to pick up an industrial part from the left table box and move it to the commanded goal position.

A validated SB3 training configuration is not included for these tasks yet.

For more information on training Reinforcement-learning policies within AGX Cave, see [getting_started.md](../../../docs/guides/getting_started.md).

Use the WARA Challenge environments with image observations enabled to collect LeRobot training data.
