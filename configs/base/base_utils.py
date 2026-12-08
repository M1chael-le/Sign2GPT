import os
from pathlib import Path


def get_checkpoint_path(base_name, name):
    ckpt_path = "/pfs/work9/workspace/scratch/ka_uvelk-models/Sign2GPT/checkpoints"
    return ckpt_path


def get_lmdb_path():
    lmdb_path = "/pfs/work9/workspace/scratch/ka_uvelk-models/Sign2GPT/lmdb"
    return lmdb_path


def use_wandb(cfg, group, tags=(), run_id=None):
    """Log to wandb (project `sign2gpt`) in addition to the text logs in the SLURM .out file.

    The wandb run id defaults to cfg.name, so a resubmitted job continues the same run.
    """
    cfg.logger_name = ["text", "wandb"]
    cfg.project_name = "sign2gpt"
    cfg.wandb_group = group
    cfg.wandb_tags = list(tags)
    if run_id is not None:
        cfg.wandb_run_id = run_id
    return cfg


def get_num_workers(bs):
    """DataLoader workers: one per CPU SLURM gave the job, minus one for the main process.

    CPUs are what the cluster bills (fairshare), so the sbatch scripts request few and the
    workers follow. Outside SLURM, the upstream default (at most 10) is used.
    """
    cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    if cpus is not None:
        return max(int(cpus) - 1, 1)
    import torch

    return min(bs, int(10 * torch.cuda.device_count()), 10)
