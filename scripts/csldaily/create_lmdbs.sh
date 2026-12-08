#!/bin/bash
#SBATCH --job-name=csl_lmdb
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/pfs/work9/workspace/scratch/ka_uvelk-models/Sign2GPT/logs/%x_%j.out
#SBATCH --chdir=/pfs/data6/home/ka/ka_stud/ka_uvelk/models/Sign2GPT

# Converts CSL-Daily frames -> mp4 -> lmdb (one lmdb per video, frames resized to
# 256x256), then verifies every lmdb. Safe to re-run: finished videos are skipped and
# broken ones are deleted by the verification so they get redone.
# Billing counts CPUs x time, so a moderate CPU count costs about the same as many
# CPUs for a shorter time, with fewer idle cores billed.
#
# Needs data/csldaily/data.tsv (scripts/csldaily/tsv_processing.py).
# Submit (from any directory):
#   sbatch ~/models/Sign2GPT/scripts/csldaily/create_lmdbs.sh

FRAMES=/pfs/work9/workspace/scratch/ka_uvelk-datasets/CSL-Daily/frames_512x512
LMDB=/pfs/work9/workspace/scratch/ka_uvelk-models/Sign2GPT/lmdb/combined_dataset/csl-daily/lmdb_videos
MP4=${TMPDIR:-/tmp}/csl_mp4
NPROC=${SLURM_CPUS_PER_TASK:-8}

source ~/miniconda3/bin/activate sign2gpt
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENCV_NUM_THREADS=1
mkdir -p "$LMDB" "$MP4"

convert() {
    name=$1
    [ -d "$LMDB/$name" ] && return 0
    python scripts/csldaily/video_creator.py --image_dir "$FRAMES" --save_dir "$MP4" --name "$name" \
        && python scripts/csldaily/image_lmdb_creator.py --id "$name" --data_dir "$MP4" --lmdb_dir "$LMDB" \
        || echo "FAILED $name"
    rm -f "$MP4/$name.mp4" "/tmp/$name.mp4"
}
export -f convert
export FRAMES LMDB MP4

# video names: first column of data.tsv (header skipped)
tail -n +2 data/csldaily/data.tsv | cut -f1 | xargs -P "$NPROC" -n 1 bash -c 'convert "$@"' _

python scripts/phoenix2014t/verify_lmdbs.py --tsv data/csldaily/data.tsv --frames_dir "$FRAMES" \
    --lmdb_dir "$LMDB" --delete_bad
