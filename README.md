
# AGXCave

A simulation environment for robotic manipulation tasks using the **AGX Dynamics** physics engine.

![AGXCave Overview](docs/figs/agxcave.png)

## Prerequisites

- AGX Dynamics >= 2.40.1.1
- Python 3.10
- Anaconda/Miniconda or Python venv/virtualenv

## Quick start

#### 1) Source AGX
```bash
# Adjust the peth/version to your local AGX install
source /opt/Algoryx/AGX-2.40.1.1/setup_env.bash
```

#### 2a) Activate and activate (conda)
```bash
# Create an environment (name as you like) using the same python version as AGX (check with agxViewer --version)
conda create -n agxcave python=3.10
conda activate env_agx
```

#### 2b) Create and activate (python venv)
```bash
# from the repo root
python3 -m venv venv
source venv/bin/activate
```

#### 3. Install package (editable)
```bash
pip install -U pip
pip install -e .
```

 **Troubleshooting (GLIBCXX\_3.4.30)**

 If you hit a `GLIBCXX_3.4.30` error on Linux with conda, try:
 `conda install -c conda-forge gcc=12.1.0`

---

## Running Environments

AGXCave environemtns can bne launched in two ways:

1. Teleoperation (interactive): control the agent with keyboard/gamepad.
2. Random agent (baseline): run episodes with a random policy. 

#### Special flag
- `--`: Everything after this is forwarded to AGX arguments. See `agxViewer --help` for available options.

### Examples
Run teleoperation while capturing video:

```bash
python scripts/teleoperation_agent.py --task Rock-Capturing-v0 --episodes 1 -- --captureVideo 1
```

Run the random agent headless:
```bash
python scripts/random_agent.py --task Rock-Capturing-v0 --episodes 5 --headless
```

### Available enviroments

- `Excavate-v0`- WIP excavation with Komatsu PC138US
- `Rock-Capturing-v0`- WIP rock capturing with Komatsu PC138US
- `Forwarder-navigate-v0`- WIP navigation with Komatsu 895 forwarder
- `Forwarder-grasping-v0` - WIP log grasping with Komatsu 895 forwarder

#### status & caveats
 - All enviroments are **templates**: reward function are not yet well-defined or thoroughly tested for training.
- `Rock-capturing-v0` is the only environment that exposes a full observation space.
- All environments define an action space and support keyboard control

## Support
- Ensure AGX is properly licensed and sourced before running
- Tested primarily on Linux, Ubuntu 22/24.