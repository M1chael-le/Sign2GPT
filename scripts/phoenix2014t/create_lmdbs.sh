#!/bin/bash
#SBATCH --job-name=phx_lmdb
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=150G
#SBATCH --time=02:00:00
#SBATCH --output=/pfs/work9/workspace/scratch/ka_uvelk-models/Sign2GPT/logs/%x_%j.out
#SBATCH --chdir=/pfs/data6/home/ka/ka_stud/ka_uvelk/models/Sign2GPT

# Converts PHOENIX-2014T frames -> mp4 -> lmdb (one lmdb per video) using the
# CSL-Daily scripts, then verifies every lmdb. Safe to re-run: finished videos
# are skipped and broken ones are deleted by the verification so they get redone.
#
# Submit (from any directory):
#   sbatch ~/models/Sign2GPT/scripts/phoenix2014t/create_lmdbs.sh

PHX=/pfs/work9/workspace/scratch/ka_uvelk-datasets/PHOENIX-2014-T-release-v3/PHOENIX-2014-T
FRAMES=$PHX/features/fullFrame-210x260px
LMDB=/pfs/work9/workspace/scratch/ka_uvelk-models/Sign2GPT/lmdb/phoenix2014t/lmdb_videos
MP4=${TMPDIR:-/tmp}/phoenix_mp4
NPROC=${SLURM_CPUS_PER_TASK:-8}

source ~/miniconda3/bin/activate sign2gpt
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENCV_NUM_THREADS=1
mkdir -p "$LMDB" "$MP4"

convert() {
    split=$1
    name=$2
    [ -d "$LMDB/$name" ] && return 0
    python scripts/csldaily/video_creator.py --image_dir "$FRAMES/$split" --save_dir "$MP4" --name "$name" \
        && python scripts/csldaily/image_lmdb_creator.py --id "$name" --data_dir "$MP4" --lmdb_dir "$LMDB" \
        || echo "FAILED $split $name"
    rm -f "$MP4/$name.mp4" "/tmp/$name.mp4"
}
export -f convert
export FRAMES LMDB MP4

for split in train dev test; do
    ls "$FRAMES/$split" | sed "s/^/$split /"
done | xargs -P "$NPROC" -n 2 bash -c 'convert "$@"' _

python scripts/phoenix2014t/verify_lmdbs.py --frames_dir "$FRAMES" --csv_dir data/phoenix2014t \
    --lmdb_dir "$LMDB" --delete_bad
