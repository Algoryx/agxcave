Here's a corrected version of your README:

# AGXCave

![AGXCave Overview](docs/figs/agxcave. a simulation environment for robotic manipulation tasks using the AGX Dynamics physics engine.

## Prerequisites

- AGX Dynamics >= 2.40.1.1
- Python 3.10
- Anaconda or Miniconda

## Setup

1. Source the AGX environment:
```bash
source /opt/Algoryx/AGX-2.40.1.1/setup_env.bash
```

2. Activate the conda environment:
```bash
conda activate env_agx
```

3. Install the AGXCave package:
```bash
pip install -e .
```

4. If you encounter an error with GLIBCXX_3.4.30, install the following:
```bash
conda install -c conda-forge gcc=12.1.0
```

## Running the Environment

You can run multiple episodes in a chosen AGXCave gym environment using the provided script:

```bash
python scripts/random_agent.py --task Rock-Capturing-v0 --episodes 5 --headless
```

### Command Line Arguments

* `--task` (required)
  - The name of the gym environment to run
  - Available options:
    - `Excavate-v0`: WIP environment for excavation using the Komatsu PC138US
    - `Rock-Capturing-v0`: WIP environment for rock capturing using the Komatsu PC138US
    - `Forwarder-navigate-v0`: WIP environment for navigation with the Komatsu 895 forwarder
  
  *Note: Observations and rewards are currently dummy implementations for all environments.*

* `--episodes` (optional)
  - Number of episodes to run
  - Default: 5