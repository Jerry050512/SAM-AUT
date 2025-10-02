#!/bin/bash

# --- Configuration ---

# Path to the NEU-RSDDS-AUG dataset
# The script expects the following structure:
# - <dataset_root>/Image_train
# - <dataset_root>/Depth_train
# - <dataset_root>/GT_train
# - <dataset_root>/Image_test
# - <dataset_root>/Depth_test
DATASET_ROOT="../datasets/NEU-RSDDS-AUG"

# Path to the pretrained SAM model checkpoint
# Download from: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
# And place it in a 'checkpoints' directory.
PRETRAINED_CHECKPOINT="./checkpoints/sam_vit_b_01ec64.pth"

# --- Environment setup ---
# Create directories for output and checkpoints if they don't exist
mkdir -p ./hy-tmp/output/predictions
mkdir -p ./checkpoints

# Check if the pretrained model exists
if [ ! -f "$PRETRAINED_CHECKPOINT" ]; then
    echo "Error: Pretrained SAM checkpoint not found at $PRETRAINED_CHECKPOINT"
    echo "Please download it from https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth and place it in the 'checkpoints' directory."
    exit 1
fi

# --- Execution ---
# The script will first train the model and then test it.
# Logs will be saved to ./hy-tmp/output/result.log
# The trained model will be saved to ./hy-tmp/output/checkpoint.pth
# Predictions will be saved to ./hy-tmp/output/predictions/

python main.py \
    --train \
    --test \
    --dataset_path "$DATASET_ROOT" \
    --checkpoint "$PRETRAINED_CHECKPOINT" \
    --model_type "vit_b" \
    --device "cuda:0" \
    --log_path "/hy-tmp/output/result.log" \
    --checkpoint_path "/hy-tmp/output/checkpoint.pth" \
    --output_dir "/hy-tmp/output/predictions/" \
    --max_epochs 5 \
    --batch_size 1 \
    --val_batch_size 1 \
    --base_lr 1e-4 \
    --val_epoch_duration 1

echo "Script finished. Check ./hy-tmp/output/ for results."