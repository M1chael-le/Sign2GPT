#!/bin/bash
#SBATCH --job-name=phx_pseudo_gloss
#SBATCH --partition=dev_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/pfs/work9/workspace/scratch/ka_uvelk-models/Sign2GPT/logs/%x_%j.out
#SBATCH --chdir=/pfs/data6/home/ka/ka_stud/ka_uvelk/models/Sign2GPT

# Creates data/phoenix2014t/processed_words.phx_pkl (spaCy lemmas of the German
# translations) and prints the number of pseudo-gloss classes, which has to match
# `num_classes` in the stage 1 config. Expects cc.de.300.bin in the repo root
# (downloaded automatically if missing).
#
# Submit (from any directory):
#   sbatch ~/models/Sign2GPT/scripts/phoenix2014t/create_pseudo_gloss.sh

source ~/miniconda3/bin/activate sign2gpt
export PYTHONNOUSERSITE=1

python scripts/pseudo_gloss_de.py || exit 1

python -c "
import pickle
d = pickle.load(open('data/phoenix2014t/processed_words.phx_pkl', 'rb'))
print('num sentences:', len(d['dict_sentence']))
print('num_classes:', len(d['dict_lem_to_id']))
"
