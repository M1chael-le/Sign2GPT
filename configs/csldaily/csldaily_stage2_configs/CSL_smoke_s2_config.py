import time

from configs.base.base_utils import use_wandb
from configs.csldaily.csldaily_stage2_configs.CSL_example_s2_config import (
    get_config as get_base_config,
)


# Quick end-to-end check of the CSL-Daily stage 2: 2 short epochs, saved to a separate
# directory so it never interferes with (or is resumed by) the real run.
# Starts from the stage 1 smoke test's checkpoint, so it only needs that smoke test.
def get_config():
    cfg = get_base_config(
        stage1_name="configs.csldaily.csldaily_stage1_configs.CSL_smoke_s1_config"
    )
    old_name = cfg.name
    cfg.name = "CSL_smoke_s2_config"
    cfg.save_dir = cfg.save_dir.replace(old_name, cfg.name)
    # warmup has to be shorter than max_epochs, else the cosine cycle is negative
    cfg.max_epochs = 2
    cfg.lr_scheduler_params.warmup_epochs = 1
    cfg.train_length = 50
    cfg.val_length = 20
    cfg.log_every = 10
    # logs to wandb (group `smoke`) to test the logging too; a new wandb run every time
    return use_wandb(cfg, group="smoke", tags=["csldaily", "stage2", "smoke"],
                     run_id=f"{cfg.name}-{time.strftime('%Y%m%d-%H%M%S')}")
