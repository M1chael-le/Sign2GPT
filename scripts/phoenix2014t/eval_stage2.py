from argparse import ArgumentParser
import importlib.util
import os
import sys
from pathlib import Path
from pprint import pprint

# make the repo root importable (configs, trainer, models, ...) like for main.py
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import ignite.distributed as idist

os.environ["TRITON_CACHE_DIR"] = "/tmp"
os.environ.setdefault("TRANSFORMERS_CACHE", "/tmp")
torch.hub.set_dir("/tmp")

# Evaluates a trained stage 2 model on dev and test with beam search (cfg.gen_params),
# reporting the autoregressive scores (`ableu`, `arouge`) that correspond to the paper.
# Uses the trainer's evaluation-only mode (cfg.run), which loads the checkpoint from
# cfg.save_dir and skips training. Every prediction/target pair is printed to stdout.

parser = ArgumentParser(parents=[])

parser.add_argument(
    "--config",
    type=str,
    default="configs/phoenix2014t/phoenix_stage2_configs/PHX_example_s2_dyn_config.py",
)

parser.add_argument(
    "--load_from_ckpt",
    type=str,
    default="best",
    choices=["best", "latest"],
)

parser.add_argument(
    "--max_batches",
    type=int,
    default=None,
    help="only evaluate this many batches per split (for smoke tests)",
)

parser.add_argument(
    "--fp8_weights",
    action="store_true",
    help="quantize the frozen LLM weights to FP8 (e4m3, per output channel) after "
    "loading the checkpoint (post-training, weight-only; adaptors/LoRA and lm_head "
    "stay as they are)",
)

params, unknown = parser.parse_known_args()


def load_config(path):
    spec = importlib.util.spec_from_file_location("eval_config", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.get_config()


def evaluate(local_rank, cfg, max_batches, fp8_weights):
    mod = importlib.import_module(cfg.main_runner, package=None)
    trainer = mod.Trainer(local_rank, cfg)  # loads the checkpoint
    _, valid_dl, test_dl = trainer.get_only_dataloaders()

    if fp8_weights:
        from models.model_utils.fp8_weights import quantize_fp8_weights

        model = getattr(trainer.model, "module", trainer.model)  # unwrap DDP
        q = quantize_fp8_weights(model.lang_model)
        print(
            f"FP8 weights: {q['layers']} linear layers, {q['params'] / 1e9:.3f}B weights, "
            f"{q['bytes_before'] / 1e9:.2f} GB -> {q['bytes_fp8'] / 1e9:.2f} GB"
        )

    results = {}
    for split, engine, dl in [
        ("dev", trainer.valid_tester, valid_dl),
        ("test", trainer.test_tester, test_dl),
    ]:
        engine.run(dl, max_epochs=1, epoch_length=max_batches)
        results[split] = engine.state.metrics

    if idist.get_rank() == 0:
        print(
            "=" * 30, "RESULTS",
            f"({cfg.save_dir}, {cfg.load_from_ckpt}{', FP8 weights' if fp8_weights else ''})",
            "=" * 30,
        )
        for split, metrics in results.items():
            print(f"[{split}]")
            pprint(
                {k: v for k, v in metrics.items() if "ableu" in k or "arouge" in k}
            )


if __name__ == "__main__":
    cfg = load_config(params.config)
    cfg.run = True
    cfg.load_from_ckpt = params.load_from_ckpt
    cfg.logger_name = ["text"]

    nproc_per_node = (
        torch.cuda.device_count() if torch.cuda.device_count() > 1 else None
    )
    with idist.Parallel("nccl", nproc_per_node=nproc_per_node) as parallel:
        parallel.run(evaluate, cfg, params.max_batches, params.fp8_weights)
