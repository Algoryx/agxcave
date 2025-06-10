# AGXCave

![AGXCave Overview](docs/figs/agxcave.png)

AGXCave is a simulation environment for robotic manipulation tasks using the AGX Dynamics physics engine.

## Prerequisites

- AGX Dynamics 2.40.1.0 or compatible version
- Python 3.10
- Conda environment manager

## Setup

1. Source the AGX environment:
```bash
source /opt/Algoryx/AGX-2.40.1.0/setup_env.bash
```

2. Activate the conda environment:
```bash
conda activate env_agx
```

## Running the Environment

You can run multiple episodes in a chosen AGXCave gym environment using the provided script:

```bash
python scripts/random_agent.py --task RobotPush-v1 --episodes 5
```

### Command Line Arguments

* `--task` (required)
  - The name of the gym environment to run
  - Available options:
    - `RobotPush-v1`: Standard robot pushing environment
    - `RobotPushSafe-v1`: Safe version with additional safety constraints

* `--episodes` (optional)
  - Number of episodes to run
  - Default: 5



