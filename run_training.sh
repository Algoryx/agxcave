#!/bin/bash
source /opt/Algoryx/AGX-2.40.1.1/setup_env.bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate env_agx
python scripts/data_collection/train_diffusion.py --output_dir ./outputs/test_sb3_diffusion --dataset_path ./datasets/sb3_policy_demo --num_epochs 10  --overwrite