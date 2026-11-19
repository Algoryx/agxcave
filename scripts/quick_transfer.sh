#!/bin/bash
# Quick script to transfer specific model checkpoint and normalization vector from cluster.
# Usage: ./quick_transfer.sh <run_name> <checkpoint_steps|final> [task_id]
#
# Examples:
# ./quick_transfer.sh 2025-08-31_20-37-42 768000
# ./quick_transfer.sh 2025-08-31_20-37-42 final

set -e  # Exit on any error

# Check arguments
if [ $# -lt 2 ]; then
    echo "Usage: $0 <run_name> <checkpoint_steps|final> [task_id]"
    echo "Examples:"
    echo "  $0 2025-08-31_20-37-42 768000"
    echo "  $0 2025-08-31_20-37-42 final"
    exit 1
fi

RUN_NAME="$1"
CHECKPOINT_STEPS="$2"
TASK_ID="${3:-agxcave/Rock-Capturing-Easy-v0}"
TASK_PATH="${TASK_ID#agxcave/}"

# Construct the full remote path
REMOTE_RUN_PATH="/home/daaboul@fzi.de/workspaces/agxcave/agxcave_outputs/sb3/${TASK_PATH}/rock_capturing_easy_sb3/${RUN_NAME}"

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="$(dirname "$SCRIPT_DIR")"

# Create local run directory with same name as cluster
LOCAL_DIR="$WORKSPACE_DIR/agxcave_outputs/sb3/$TASK_PATH/rock_capturing_easy_sb3/$RUN_NAME"

echo "Creating local directory: $LOCAL_DIR"
mkdir -p "$LOCAL_DIR"

# Set file names based on checkpoint steps or final
if [ "$CHECKPOINT_STEPS" = "final" ]; then
    CHECKPOINT_FILE="final_model.zip"
    NORMALIZE_FILE="vec_normalize.pkl"
    echo "Transferring final model files"
else
    CHECKPOINT_FILE="model_checkpoint_${CHECKPOINT_STEPS}_steps.zip"
    NORMALIZE_FILE="vec_normalize_${CHECKPOINT_STEPS}_steps.pkl"
    echo "Transferring checkpoint: $CHECKPOINT_STEPS steps"
fi
echo "From: $REMOTE_RUN_PATH"

# Use SSH connection multiplexing to avoid multiple password prompts
SSH_CONTROL_PATH="/tmp/ssh_control_agx_$$"

# Set up SSH master connection
echo "Establishing SSH connection..."
ssh -o PubkeyAuthentication=no -o PreferredAuthentications=password -o ControlMaster=yes -o ControlPath="$SSH_CONTROL_PATH" -o ControlPersist=30 -l daaboul@fzi.de fzi-gpu-mgmt-01.fzi.de "echo 'SSH connection established'"

if [ $? -ne 0 ]; then
    echo "Error: Failed to establish SSH connection"
    exit 1
fi

# Now use the master connection for file transfers (no more password prompts!)
echo "Copying $CHECKPOINT_FILE..."
scp -o ControlPath="$SSH_CONTROL_PATH" "daaboul@fzi.de@fzi-gpu-mgmt-01.fzi.de:${REMOTE_RUN_PATH}/${CHECKPOINT_FILE}" "$LOCAL_DIR/"

if [ $? -ne 0 ]; then
    echo "Error: Failed to copy $CHECKPOINT_FILE"
    # Clean up SSH connection
    ssh -o ControlPath="$SSH_CONTROL_PATH" -O exit daaboul@fzi.de@fzi-gpu-mgmt-01.fzi.de 2>/dev/null
    exit 1
fi

echo "Copying $NORMALIZE_FILE..."
scp -o ControlPath="$SSH_CONTROL_PATH" "daaboul@fzi.de@fzi-gpu-mgmt-01.fzi.de:${REMOTE_RUN_PATH}/${NORMALIZE_FILE}" "$LOCAL_DIR/" 2>/dev/null || {
    echo "Warning: Could not copy $NORMALIZE_FILE (might not exist)"
}

# Keep effective training configuration beside the transferred checkpoint.
for CONFIG_FILE in env.yaml agent.yaml; do
    scp -o ControlPath="$SSH_CONTROL_PATH" "daaboul@fzi.de@fzi-gpu-mgmt-01.fzi.de:${REMOTE_RUN_PATH}/${CONFIG_FILE}" "$LOCAL_DIR/" 2>/dev/null || {
        echo "Warning: Could not copy $CONFIG_FILE (might not exist in an older run)"
    }
done

# Close SSH master connection
ssh -o ControlPath="$SSH_CONTROL_PATH" -O exit daaboul@fzi.de@fzi-gpu-mgmt-01.fzi.de 2>/dev/null



echo ""
echo "Transfer completed successfully!"
echo "Files copied to: $LOCAL_DIR"
echo ""
echo "Available files:"
ls -la "$LOCAL_DIR"
