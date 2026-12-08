from configs.base.base_utils import use_wandb
from configs.csldaily.csldaily_stage2_configs.CSL_example_s2_config import (
    get_config as get_base_config,
)


# CSL-Daily stage 2 (translation with XGLM-1.7B) as in the README (CSL_example_s2_config),
# starting from the best checkpoint of CSL_run_s1_config, logged to wandb.
def get_config():
    cfg = get_base_config(
        stage1_name="configs.csldaily.csldaily_stage1_configs.CSL_run_s1_config"
    )
    cfg.name = "CSL_run_s2_config"
    cfg.save_dir = cfg.save_dir.replace("CSL_example_s2_config", cfg.name)
    return use_wandb(cfg, group="csldaily", tags=["stage2"])
