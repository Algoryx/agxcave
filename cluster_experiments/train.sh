#!/bin/bash
#SBATCH --job-name=agx_saferl_train
#SBATCH --partition=H100-MIG
#SBATCH --gpus=3g.40gb:1
#SBATCH --nodes=1                   
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=10          
#SBATCH --time=08:00:00              
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Optional: Create logs directory if it doesn't exist
mkdir -p logs

# Set up AGX environment
source $AGX_DIR/setup_env.bash
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:~/lib:/home/daaboul@fzi.de/miniconda3/envs/env_agx/lib:$LD_LIBRARY_PATH

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate env_agx

# Set maximum parallel threads for CPU environments
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# Run your training script (GPU will be used automatically)
python scripts/reinforcement_learning/sb3/train.py --task agxcave/Rock-Capturing-Easy-v0  --headless ---normalize --save-freq 20000 --device cuda --logger wandb --num-envs 18

