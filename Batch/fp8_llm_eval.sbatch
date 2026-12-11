#!/bin/bash
#SBATCH --job-name=s2g-fp8
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48000
#SBATCH --time=03:00:00
#SBATCH --output=/pfs/work9/workspace/scratch/ka_uvelk-models/Sign2GPT/logs/slurm-%x-%j.out
#SBATCH --error=/pfs/work9/workspace/scratch/ka_uvelk-models/Sign2GPT/logs/slurm-%x-%j.err

# Post-training FP8 quantization of the XGLM language model with real FP8 storage and
# kernels (torchao), the same variants and measurements as SpaMo's FP8 evaluation.
# The training env (PyTorch 2.3) cannot run real FP8, so the evaluation is split:
#   1. env sign2gpt:     scripts/fp8/dump_llm_inputs.py runs the sign encoder over the
#                        test set, saves the LLM inputs, and generates with the original
#                        pipeline (the reference the split is checked against)
#   2. env sign2gpt-fp8: scripts/fp8/eval_llm_fp8.py evaluates each variant on those
#                        inputs (PyTorch 2.12, torchao 0.18, transformers 4.31)
#   3. scripts/fp8/collect_fp8.py writes results.csv and prints a table
# Output: $WS/fp8_eval/<config name>/
#
# Usage: sbatch Batch/fp8_llm_eval.sbatch CONFIG [best|latest] [max_batches] [variants...]
#   default variants: fp32 none fp8_w fp8_w_all fp8_w8a8
#   sbatch Batch/fp8_llm_eval.sbatch configs/phoenix2014t/phoenix_stage2_configs/PHX_retrain_s2_config.py
#   sbatch Batch/fp8_llm_eval.sbatch configs/csldaily/csldaily_stage2_configs/CSL_run_s2_config.py
# Smoke test: sbatch -p dev_gpu_h100 -t 00:30:00 Batch/fp8_llm_eval.sbatch CONFIG best 3

set -euo pipefail

CONFIG="$1"
CKPT="${2:-best}"
MAX_BATCHES="${3:-}"
VARIANTS=("${@:4}")
[ ${#VARIANTS[@]} -eq 0 ] && VARIANTS=(fp32 none fp8_w fp8_w_all fp8_w8a8)
WS=/pfs/work9/workspace/scratch/ka_uvelk-models/Sign2GPT
REPO=/pfs/data6/home/ka/ka_stud/ka_uvelk/models/Sign2GPT
NAME=$(basename "$CONFIG" .py)
OUT="$WS/fp8_eval/$NAME${MAX_BATCHES:+_smoke$MAX_BATCHES}"

source /home/ka/ka_stud/ka_uvelk/miniconda3/etc/profile.d/conda.sh
cd "$REPO"
export TRANSFORMERS_CACHE="$WS/hf_cache"
export HF_HUB_OFFLINE=1
cp "$WS/pretrained/dinov2_vits14_pretrain.pth" /tmp/tmp.pth

echo "code: $REPO @ $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD)"
echo "config: $CONFIG ($CKPT), output: $OUT, variants: ${VARIANTS[*]}"
nvidia-smi --query-gpu=name,memory.total --format=csv

echo "===== dump (env sign2gpt) ====="
conda activate sign2gpt
srun python scripts/fp8/dump_llm_inputs.py --config "$CONFIG" --load_from_ckpt "$CKPT" \
    --out "$OUT" ${MAX_BATCHES:+--max_batches "$MAX_BATCHES"}

conda activate sign2gpt-fp8
python -c "import torch, torchao, transformers; print('env sign2gpt-fp8:', torch.__version__, torchao.__version__, transformers.__version__)"
for V in "${VARIANTS[@]}"; do
    echo "===== $V ====="
    srun python scripts/fp8/eval_llm_fp8.py --dump "$OUT" --variant "$V"
done

echo "===== results ====="
python scripts/fp8/collect_fp8.py "$OUT"
