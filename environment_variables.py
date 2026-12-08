import os
import socket


CONFIG = {
    # WANDB_API_KEY: not set here, wandb uses the login in ~/.netrc (`wandb login`)
    "WANDB_IGNORE_GLOBS": "*.patch",
    "WANDB_DISABLE_CODE": "true",
    "TOKENIZERS_PARALLELISM": "false",
    "WANDB_DIR": "/tmp",
    "WANDB_CACHE_DIR": "/tmp",
    "WANDB_CONFIG_DIR": "/tmp",
    # "CUDA_LAUNCH_BLOCKING": "1", # ADD IF ISSUES WITH CUDA
    "WANDB_HOST": (
        f"{socket.gethostname()}"
        if os.getenv("SLURM_JOB_ID") is None
        else f"{os.getenv('SLURM_JOB_ID')}-{socket.gethostname()}"
    ),
}
