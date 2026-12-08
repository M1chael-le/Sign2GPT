from configs.base.base_utils import use_wandb
from configs.csldaily.csldaily_stage1_configs.CSL_example_s1_config import (
    get_config as get_base_config,
)


# CSL-Daily stage 1 (pseudo-gloss pretraining) as in the README (CSL_example_s1_config),
# logged to wandb (project `sign2gpt`, group `csldaily`), saved to its own directory.
def get_config():
    cfg = get_base_config()
    cfg.name = "CSL_run_s1_config"
    cfg.save_dir = cfg.save_dir.replace("CSL_example_s1_config", cfg.name)
    return use_wandb(cfg, group="csldaily", tags=["stage1"])
