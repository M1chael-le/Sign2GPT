from argparse import ArgumentParser
import gc
import importlib.util
import json
import os
import time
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
    "--compress",
    nargs="+",
    choices=["none", "fp8_w"],
    default=None,
    help="compression evaluation instead of the normal one: test split only, each "
    "variant in turn on the same GPU (none = the model as stored, fp8_w = post-training "
    "FP8 weight-only quantization of the LLM, models/model_utils/fp8_weights.py), "
    "reporting BLEU/ROUGE plus model size, GPU memory, generation and compression time",
)

params, unknown = parser.parse_known_args()


def load_config(path):
    spec = importlib.util.spec_from_file_location("eval_config", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.get_config()


def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


def compression_eval(trainer, cfg, test_dl, max_batches, variants):
    """Test split for each variant in turn (same process and GPU, so the numbers
    compare). Measures, like SpaMo's FP8 evaluation (spamo/t5_slt.py there):
      llm/sign_encoder/model_size_gb  bytes of parameters + buffers (FP8 data + scales)
      weights_on_gpu_gb, peak_mem_gb, peak_reserved_gb  GPU memory (whole model)
      gen_ms_per_sample(_warm)  LLM generation (lang_model.generate) per test sentence,
                                _warm without the first batch
      test_time_s, compress_time_s
    """
    from models.model_utils.fp8_weights import quantize_fp8_weights, tensor_bytes

    assert variants == sorted(variants, key=["none", "fp8_w"].index), \
        "quantization is in place: give none before fp8_w"
    model = getattr(trainer.model, "module", trainer.model)  # unwrap DDP
    lm = model.lang_model

    gen_times = []
    generate = lm.generate

    def timed_generate(*args, **kwargs):  # the LLM part of the test step
        t0 = sync_time()
        out = generate(*args, **kwargs)
        gen_times.append((sync_time() - t0, kwargs["input_ids"].shape[0]))
        return out

    lm.generate = timed_generate
    out_dir = os.path.join(cfg.save_dir, "compression_eval")
    os.makedirs(out_dir, exist_ok=True)
    for variant in variants:
        t0 = sync_time()
        if variant == "fp8_w":
            stats = quantize_fp8_weights(lm)
        else:
            stats = {"quantized_linear_layers": 0, "quantized_params": 0}
        stats["compress_time_s"] = sync_time() - t0
        stats["llm_size_gb"] = tensor_bytes(lm) / 1e9
        stats["sign_encoder_size_gb"] = (tensor_bytes(model.sign_model) + tensor_bytes(model.post_model)) / 1e9
        stats["model_size_gb"] = tensor_bytes(model) / 1e9
        stats["llm_params_m"] = sum(p.numel() for p in lm.parameters()) / 1e6 + stats["quantized_params"] / 1e6
        print(f"Compression {variant}: {stats}", flush=True)

        # the engine keeps the last batch and its outputs (logits over the vocabulary)
        # from the previous variant; drop them so they are not counted
        trainer.test_tester.state.output = None
        trainer.test_tester.state.batch = None
        gc.collect()
        torch.cuda.empty_cache()
        stats["weights_on_gpu_gb"] = torch.cuda.memory_allocated() / 1e9
        torch.cuda.reset_peak_memory_stats()
        gen_times.clear()
        t0 = sync_time()
        trainer.test_tester.run(test_dl, max_epochs=1, epoch_length=max_batches)
        stats["test_time_s"] = sync_time() - t0
        stats["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
        stats["peak_reserved_gb"] = torch.cuda.max_memory_reserved() / 1e9
        n = sum(b for _, b in gen_times)
        stats["n_samples"] = n
        stats["gen_time_s"] = sum(t for t, _ in gen_times)
        stats["gen_ms_per_sample"] = 1000 * stats["gen_time_s"] / n
        if len(gen_times) > 1:
            stats["gen_ms_per_sample_warm"] = (
                1000 * sum(t for t, _ in gen_times[1:]) / sum(b for _, b in gen_times[1:])
            )
        for k, v in trainer.test_tester.state.metrics.items():
            if "ableu" in k or "arouge" in k:
                if isinstance(v, dict):
                    stats.update({f"{k.split('/')[-1]}_{m}": float(x) for m, x in v.items()})
                else:
                    stats[k.split("/")[-1]] = float(v)
        stats.update(variant=variant, slurm_job=os.environ.get("SLURM_JOB_ID", ""),
                     gpu=torch.cuda.get_device_name(), torch_version=torch.__version__)
        if idist.get_rank() == 0:
            with open(os.path.join(out_dir, f"{variant}.json"), "w") as f:
                json.dump(stats, f, indent=1)
            print(f"RESULT {variant}: {json.dumps(stats)}", flush=True)


def evaluate(local_rank, cfg, max_batches, compress):
    mod = importlib.import_module(cfg.main_runner, package=None)
    trainer = mod.Trainer(local_rank, cfg)  # loads the checkpoint
    _, valid_dl, test_dl = trainer.get_only_dataloaders()

    if compress:
        compression_eval(trainer, cfg, test_dl, max_batches, compress)
        return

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
            f"({cfg.save_dir}, {cfg.load_from_ckpt})",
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
        parallel.run(evaluate, cfg, params.max_batches, params.compress)
