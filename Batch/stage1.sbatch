#!/bin/bash
#SBATCH --job-name=s2g-stage1
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64000
#SBATCH --time=72:00:00
#SBATCH --output=/pfs/work9/workspace/scratch/ka_uvelk-models/Sign2GPT/logs/slurm-%x-%j.out
#SBATCH --error=/pfs/work9/workspace/scratch/ka_uvelk-models/Sign2GPT/logs/slurm-%x-%j.err

# Sign2GPT stage 1: pseudo-gloss pretraining of the sign encoder on Phoenix14T.
# Batch size = 8 x number of GPUs (set in the config). Resumes automatically from
# the latest checkpoint in the save_dir if the job is resubmitted.
#
# Usage: sbatch Batch/stage1.sbatch [config]
#
# Smoke test first (1 short epoch, own save_dir, ~10 min):
#   sbatch -p dev_gpu_h100 -t 00:30:00 Batch/stage1.sbatch \
#     configs/phoenix2014t/phoenix_stage1_configs/PHX_smoke_s1_config.py

set -euo pipefail

CONFIG="${1:-configs/phoenix2014t/phoenix_stage1_configs/PHX_example_s1_dyn_config.py}"
WS=/pfs/work9/workspace/scratch/ka_uvelk-models/Sign2GPT

source /home/ka/ka_stud/ka_uvelk/miniconda3/etc/profile.d/conda.sh
conda activate sign2gpt
cd /pfs/data6/home/ka/ka_stud/ka_uvelk/models/Sign2GPT

# The DINOv2 loader reads /tmp/tmp.pth (loaded with strict=False), so make sure it
# is the verified ViT-S/14 checkpoint and not a stale file.
cp "$WS/pretrained/dinov2_vits14_pretrain.pth" /tmp/tmp.pth

nvidia-smi --query-gpu=name,memory.total --format=csv
# ignite reads the SLURM task layout (SLURM_NTASKS/PROCID/LOCALID), so launch via srun.
srun python main.py --config="$CONFIG"
