from pathlib import Path


def get_checkpoint_path(base_name, name):
    ckpt_path = "/pfs/work9/workspace/scratch/ka_uvelk-models/Sign2GPT/checkpoints"
    return ckpt_path


def get_lmdb_path():
    lmdb_path = "/pfs/work9/workspace/scratch/ka_uvelk-models/Sign2GPT/lmdb"
    return lmdb_path
