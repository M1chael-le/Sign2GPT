import importlib

from configs.base.base_utils import use_wandb
from configs.phoenix2014t.phoenix_stage2_configs.PHX_example_s2_dyn_config import (
    get_config as get_base_config,
)
from train_utils.checkpoint_helpers import get_best_checkpoint_details


# Retrain of PHX_example_s2_dyn_config with identical settings, logged to wandb.
# Starts from the best checkpoint of the stage 1 retrain (PHX_retrain_s1_config),
# not the first run's stage 1, and saves to its own directory.
def get_config():
    cfg = get_base_config()
    cfg.name = "PHX_retrain_s2_config"
    cfg.save_dir = cfg.save_dir.replace("PHX_example_s2_dyn_config", cfg.name)

    cfg.stage1_name = "configs.phoenix2014t.phoenix_stage1_configs.PHX_retrain_s1_config"
    stage1_config = importlib.import_module(cfg.stage1_name).get_config()
    stage1_ckpt = get_best_checkpoint_details(
        stage1_config.save_dir, best_checkpoint_name="_result_checkpoint_"
    )[0]
    assert stage1_ckpt, f"no best stage 1 checkpoint in {stage1_config.save_dir}"
    cfg.model_params.stage1_ckpt = str(stage1_ckpt)
    return use_wandb(cfg, group="phoenix2014t", tags=["stage2", "retrain"])
