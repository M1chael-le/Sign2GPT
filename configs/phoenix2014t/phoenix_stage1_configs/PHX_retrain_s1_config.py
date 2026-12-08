from configs.base.base_utils import use_wandb
from configs.phoenix2014t.phoenix_stage1_configs.PHX_example_s1_dyn_config import (
    get_config as get_base_config,
)


# Retrain of PHX_example_s1_dyn_config with identical settings, logged to wandb
# (training curves, GPU/system stats, epoch times, peak GPU memory). Saves to its own
# directory, so it neither resumes from nor overwrites the first run.
def get_config():
    cfg = get_base_config()
    cfg.name = "PHX_retrain_s1_config"
    cfg.save_dir = cfg.save_dir.replace("PHX_example_s1_dyn_config", cfg.name)
    return use_wandb(cfg, group="phoenix2014t", tags=["stage1", "retrain"])
