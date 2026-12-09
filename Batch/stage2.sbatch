#!/bin/bash
#SBATCH --job-name=s2g-stage2
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48000
#SBATCH --time=16:00:00
#SBATCH --output=/pfs/work9/workspace/scratch/ka_uvelk-models/Sign2GPT/logs/slurm-%x-%j.out
#SBATCH --error=/pfs/work9/workspace/scratch/ka_uvelk-models/Sign2GPT/logs/slurm-%x-%j.err

# Sign2GPT stage 2: translation training (stage 1 sign encoder + XGLM-1.7B with
# gated adapters/LoRA) on Phoenix14T. Needs the best stage 1 checkpoint, which the
# config looks up when it is loaded. Batch size = 8 x number of GPUs. Resumes
# automatically from the latest checkpoint in the save_dir if resubmitted.
# Real beam-search BLEU on dev (`ableu`) is only computed every 10 epochs; test
# scores come from Batch/eval_stage2.sbatch afterwards.
#
# Default config: the wandb-logged retrain (PHX_retrain_s2_config), which starts from
# the best checkpoint of the stage 1 retrain. To start right after stage 1:
#   sbatch --dependency=afterok:<stage1 job id> Batch/stage2.sbatch
#
# Usage: sbatch Batch/stage2.sbatch [config]
#
# CSL-Daily (2.6x the data, ~17 h+; pass a longer time limit):
#   sbatch -t 40:00:00 Batch/stage2.sbatch configs/csldaily/csldaily_stage2_configs/CSL_run_s2_config.py
#
# Smoke test first (2 short epochs, own save_dir):
#   sbatch -p dev_gpu_h100 -t 00:30:00 Batch/stage2.sbatch \
#     configs/phoenix2014t/phoenix_stage2_configs/PHX_smoke_s2_config.py

# Resources: billing (fairshare) on this cluster counts CPUs only, so few are requested.
# First run (16 CPUs, 8 workers): ~4.0 cores busy on average, 20.1 GB RAM peak.
# DataLoader workers = CPUs - 1 (configs/base/base_utils.py:get_num_workers).

set -euo pipefail

CONFIG="${1:-configs/phoenix2014t/phoenix_stage2_configs/PHX_retrain_s2_config.py}"
WS=/pfs/work9/workspace/scratch/ka_uvelk-models/Sign2GPT

source /home/ka/ka_stud/ka_uvelk/miniconda3/etc/profile.d/conda.sh
conda activate sign2gpt
cd /pfs/data6/home/ka/ka_stud/ka_uvelk/models/Sign2GPT

# XGLM-1.7B is pre-downloaded here (main.py keeps a TRANSFORMERS_CACHE that is set).
export TRANSFORMERS_CACHE="$WS/hf_cache"
export HF_HUB_OFFLINE=1

# The DINOv2 loader reads /tmp/tmp.pth (loaded with strict=False), so make sure it
# is the verified ViT-S/14 checkpoint and not a stale file.
cp "$WS/pretrained/dinov2_vits14_pretrain.pth" /tmp/tmp.pth

# wandb: login from ~/.netrc; local run files kept in the workspace (not the node's /tmp)
export WANDB_DIR="$WS/wandb"
mkdir -p "$WANDB_DIR"

nvidia-smi --query-gpu=name,memory.total --format=csv
# ignite reads the SLURM task layout (SLURM_NTASKS/PROCID/LOCALID), so launch via srun.
srun python main.py --config="$CONFIG"
