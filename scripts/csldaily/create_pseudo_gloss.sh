#!/bin/bash
#SBATCH --job-name=csl_pseudo_gloss
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/pfs/work9/workspace/scratch/ka_uvelk-models/Sign2GPT/logs/%x_%j.out
#SBATCH --chdir=/pfs/data6/home/ka/ka_stud/ka_uvelk/models/Sign2GPT

# Creates data/csldaily/processed_words.csl_pkl (spaCy zh_core_web_sm pseudo-glosses of
# the Chinese translations) and prints the number of pseudo-gloss classes, which has to
# match `num_classes` in the CSL stage 1 config. Also downloads the Chinese fastText
# vectors (cc.zh.300.bin, ~7 GB) into the workspace and links them into the repo root,
# where the pseudo-gloss head loads them from during training.
#
# Needs data/csldaily/data.tsv (scripts/csldaily/tsv_processing.py).
# Submit (from any directory):
#   sbatch ~/models/Sign2GPT/scripts/csldaily/create_pseudo_gloss.sh

set -euo pipefail
FT=/pfs/work9/workspace/scratch/ka_uvelk-models/Sign2GPT/fasttext

source ~/miniconda3/bin/activate sign2gpt
export PYTHONNOUSERSITE=1

mkdir -p "$FT"
(cd "$FT" && python -c "import fasttext.util; fasttext.util.download_model('zh', if_exists='ignore')")
rm -f "$FT/cc.zh.300.bin.gz"
ln -sfn "$FT/cc.zh.300.bin" cc.zh.300.bin

python scripts/csldaily/pseudo_gloss_zn.py

python -c "
import pickle
d = pickle.load(open('data/csldaily/processed_words.csl_pkl', 'rb'))
print('num sentences:', len(d['dict_sentence']))
print('num_classes:', len(d['dict_lem_to_id']))
"
