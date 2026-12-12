#!/bin/bash
#SBATCH --job-name=s2g-eval
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24000
#SBATCH --time=01:00:00
#SBATCH --output=/pfs/work9/workspace/scratch/ka_uvelk-models/Sign2GPT/logs/slurm-%x-%j.out
#SBATCH --error=/pfs/work9/workspace/scratch/ka_uvelk-models/Sign2GPT/logs/slurm-%x-%j.err

# Evaluates a trained stage 2 model on Phoenix14T dev and test with beam search
# (4 beams) and prints BLEU-1..4 and ROUGE-L (`ableu`/`arouge`, the paper's metrics).
# All predictions are printed to the .out log; the scores are at the end.
#
# Usage: sbatch Batch/eval_stage2.sbatch [config] [best|latest] [max_batches]
# Default config: the retrain; for the first run pass
#   configs/phoenix2014t/phoenix_stage2_configs/PHX_example_s2_dyn_config.py
# CSL-Daily: configs/csldaily/csldaily_stage2_configs/CSL_run_s2_config.py
#   (BLEU/ROUGE on characters, apply_metric_splitter = True)
#
# Smoke test (5 batches per split):
#   sbatch -p dev_gpu_h100 -t 00:30:00 Batch/eval_stage2.sbatch \
#     configs/phoenix2014t/phoenix_stage2_configs/PHX_smoke_s2_config.py latest 5
#
# Compression evaluation (test split only): the model as stored and with post-training
# FP8 weight-only quantization of the LLM (adaptors/LoRA and lm_head stay as stored), in
# one job on the same GPU; reports BLEU/ROUGE plus model size, GPU memory, generation and
# compression time, also written to <save_dir>/compression_eval/<variant>.json.
# Add --compress after the first three arguments (max_batches may be ""):
#   sbatch -t 02:00:00 Batch/eval_stage2.sbatch \
#     configs/phoenix2014t/phoenix_stage2_configs/PHX_retrain_s2_config.py best "" --compress none fp8_w

# Resources: billing (fairshare) on this cluster counts CPUs only, so few are requested.
# First eval (16 CPUs): ~1.1 cores busy on average, 16 GB RAM peak.
# DataLoader workers = CPUs - 1 (configs/base/base_utils.py:get_num_workers).

set -euo pipefail

CONFIG="${1:-configs/phoenix2014t/phoenix_stage2_configs/PHX_retrain_s2_config.py}"
CKPT="${2:-best}"
MAX_BATCHES="${3:-}"
WS=/pfs/work9/workspace/scratch/ka_uvelk-models/Sign2GPT

source /home/ka/ka_stud/ka_uvelk/miniconda3/etc/profile.d/conda.sh
conda activate sign2gpt
cd /pfs/data6/home/ka/ka_stud/ka_uvelk/models/Sign2GPT

export TRANSFORMERS_CACHE="$WS/hf_cache"
export HF_HUB_OFFLINE=1
cp "$WS/pretrained/dinov2_vits14_pretrain.pth" /tmp/tmp.pth

nvidia-smi --query-gpu=name,memory.total --format=csv
srun python scripts/phoenix2014t/eval_stage2.py --config "$CONFIG" --load_from_ckpt "$CKPT" \
    ${MAX_BATCHES:+--max_batches "$MAX_BATCHES"} "${@:4}"
