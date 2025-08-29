# Data Collection for LeRobot

This directory contains scripts for collecting demonstration data from AGX Cave environments and saving it in LeRobot dataset format.

## Scripts

### `collect_lerobot_dataset.py`
Basic data collection script that collects random action data from AGX Cave environments.

**Usage:**
```bash
python collect_lerobot_dataset.py --env_cfg RockCapturingEnvCfg --dataset_name agx_excavator_demo --num_episodes 50
```

**Arguments:**
- `--env_cfg`: Environment configuration class name (default: RockCapturingEnvCfg)
- `--dataset_name`: Name for the dataset (required)
- `--num_episodes`: Number of episodes to collect (default: 10)
- `--fps`: Frames per second for the dataset (default: 60)
- `--output_dir`: Output directory for the dataset (default: ./datasets)
- `--robot_type`: Robot type identifier (default: agx_excavator)
- `--task_name`: Task name for the collected episodes (default: excavation_demo)
- `--headless`: Run simulation in headless mode

### `collect_with_teleoperation.py`
Advanced data collection script with teleoperation support for human demonstrations.

**Usage:**
```bash
python collect_with_teleoperation.py --env_cfg RockCapturingEnvCfg --dataset_name agx_excavator_human_demo --control_mode keyboard
```

**Arguments:**
- All arguments from basic script, plus:
- `--control_mode`: Teleoperation control mode (keyboard, joystick)
- `--max_episodes`: Maximum number of episodes to collect (optional)

**Teleoperation Controls:**
- `n/N` - Start new episode
- `s/S` - Stop current episode and save
- `SPACE` - Toggle data collection (pause/resume)
- `h/H` - Show help
- `q/Q` - Quit program

## Dataset Format

The collected data will be saved in LeRobot dataset format with the following structure:

```
datasets/
└── your_dataset_name/
    ├── data/
    │   └── chunk-000/
    │       ├── episode_000000.parquet
    │       ├── episode_000001.parquet
    │       └── ...
    ├── meta/
    │   ├── episodes.jsonl
    │   ├── info.json
    │   ├── stats.json
    │   └── tasks.jsonl
    └── videos/
        └── chunk-000/
            ├── observation.images.camera/
            │   ├── episode_000000.mp4
            │   ├── episode_000001.mp4
            │   └── ...
            └── ...
```

## Features Detected

The scripts automatically detect and include:

- **Image observations**: Camera feeds are converted to CHW format and compressed as videos
- **State observations**: Robot state vectors (joint positions, velocities, etc.)
- **Actions**: Control commands sent to the robot
- **Metadata**: Episode information, timestamps, task labels

## Using Collected Data with LeRobot

Once you have collected data, you can use it directly with LeRobot algorithms:

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

# Load your dataset
dataset = LeRobotDataset("your_dataset_name", root="./datasets/your_dataset_name")

# Use with LeRobot training
from lerobot.scripts.train import train
train_cfg = TrainConfig(dataset_repo_id="your_dataset_name")
# ... continue with training
```

## Requirements

Make sure you have the following dependencies installed:

- AGX Cave environment
- LeRobot
- PyTorch
- OpenCV (for image processing)
- Gymnasium

## Notes

1. **Camera Format**: The scripts automatically convert HWC format from the environment to CHW format required by LeRobot.

2. **Video Compression**: Images are saved as compressed videos by default to reduce storage space.

3. **Teleoperation Integration**: You may need to modify the teleoperation scripts to integrate with your specific teleoperation system.

4. **Episode Management**: Episodes are automatically saved when they end (due to termination conditions) or when manually stopped.

5. **Error Handling**: Both scripts include error handling and will attempt to save partial episodes if interrupted.