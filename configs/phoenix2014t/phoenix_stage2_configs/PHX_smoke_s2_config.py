import time

from configs.base.base_utils import use_wandb
from configs.phoenix2014t.phoenix_stage2_configs.PHX_example_s2_dyn_config import (
    get_config as get_base_config,
)


# Quick end-to-end check of PHX_example_s2_dyn_config: 2 short epochs, saved to a
# separate directory so it never interferes with (or is resumed by) the real run.
# Like the real config, it needs a best stage 1 checkpoint to exist.
def get_config():
    cfg = get_base_config()
    cfg.name = "PHX_smoke_s2_config"
    cfg.save_dir = cfg.save_dir.replace("PHX_example_s2_dyn_config", cfg.name)
    # warmup has to be shorter than max_epochs, else the cosine cycle is negative
    cfg.max_epochs = 2
    cfg.lr_scheduler_params.warmup_epochs = 1
    cfg.train_length = 30
    cfg.val_length = 10
    cfg.log_every = 10
    # logs to wandb (group `smoke`) to test the logging too; a new wandb run every time
    return use_wandb(cfg, group="smoke", tags=["stage2", "smoke"],
                     run_id=f"{cfg.name}-{time.strftime('%Y%m%d-%H%M%S')}")
