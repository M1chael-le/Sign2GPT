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
