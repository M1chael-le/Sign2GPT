from configs.phoenix2014t.phoenix_stage1_configs.PHX_example_s1_dyn_config import (
    get_config as get_base_config,
)


# Quick end-to-end check of PHX_example_s1_dyn_config: 2 short epochs, saved to a
# separate directory so it never interferes with (or is resumed by) the real run.
def get_config():
    cfg = get_base_config()
    cfg.name = "PHX_smoke_s1_config"
    cfg.save_dir = cfg.save_dir.replace("PHX_example_s1_dyn_config", cfg.name)
    # warmup has to be shorter than max_epochs, else the cosine cycle is negative
    cfg.max_epochs = 2
    cfg.lr_scheduler_params.warmup_epochs = 1
    cfg.train_length = 50
    cfg.val_length = 20
    cfg.log_every = 10
    return cfg
