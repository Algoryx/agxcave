#!/bin/bash
#SBATCH --job-name=agx_sb3_stable_64env
#SBATCH --partition=H100-MIG
#SBATCH --gpus=3g.40gb:1
#SBATCH --nodes=1                   
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32          # Reduced from 70 - optimal for 64 envs
#SBATCH --mem=64G                   # Added explicit memory request
#SBATCH --time=10:00:00             # Increased for longer training
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Create logs directory if it doesn't exist
mkdir -p logs

# Set up AGX environment
source $AGX_DIR/setup_env.bash
export LD_LIBRARY_PATH=/home/daaboul@fzi.de/miniconda3/envs/env_agx/lib:~/lib:/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate env_agx

# Optimized threading for 64 environments
export OMP_NUM_THREADS=1            # Single thread per env for better parallelization
export MKL_NUM_THREADS=1            # Intel MKL threading
export NUMBA_NUM_THREADS=1          # Numba threading
export OPENBLAS_NUM_THREADS=1       # OpenBLAS threading

# CUDA optimizations
export CUDA_VISIBLE_DEVICES=0       # Ensure single GPU usage
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# Memory optimizations
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

python scripts/reinforcement_learning/sb3/train.py \
    --task agxcave/Rock-Capturing-Easy-v0 \
    --headless \
    --logger wandb \
    --device cuda \
    --save-freq 50000 \
    --checkpoint logs/sb3/rock_capturing_easy_sb3/2025-09-10_17-10-17/final_model.zip \
    --num-envs 36 \
    --total-timesteps 20000000