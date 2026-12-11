"""Step 1 of the FP8 evaluation (env sign2gpt): run the sign encoder once over the test
set and save what the language model receives, so that the LLM can be evaluated with
real FP8 in a newer PyTorch (step 2, eval_llm_fp8.py in env sign2gpt-fp8).

Loads the stage 2 checkpoint exactly like scripts/phoenix2014t/eval_stage2.py (the
trainer's evaluation mode) and saves per test batch, in loader order:
  text_ids   the pretext ids generation starts from
  adaptor_x  the sign features after the post model (inputs_adaptors of XGLM)
  adaptor_mask
  ref_ids    the ids the original pipeline generates (fp32 LLM, bf16 autocast, beam
             search with cfg.gen_params): the reference the split is checked against
  sentences  the target sentences
plus the tokenizer and the settings needed to rebuild the LLM and score its output.
"""
from argparse import ArgumentParser
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import ignite.distributed as idist

os.environ["TRITON_CACHE_DIR"] = "/tmp"
os.environ.setdefault("TRANSFORMERS_CACHE", "/tmp")
torch.hub.set_dir("/tmp")

from s2g_scoring import decode, score, targets  # noqa: E402
from train_utils.checkpoint_helpers import (  # noqa: E402
    get_best_checkpoint_details,
    get_latest_saved_file,
)

parser = ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--load_from_ckpt", default="best", choices=["best", "latest"])
parser.add_argument("--out", required=True, help="output directory")
parser.add_argument("--max_batches", type=int, default=None)
params, _ = parser.parse_known_args()


def load_config(path):
    spec = importlib.util.spec_from_file_location("eval_config", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.get_config()


def nbytes(module):
    return sum(t.numel() * t.element_size() for t in [*module.parameters(), *module.buffers()])


def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


def dump(local_rank, cfg, out, max_batches):
    if cfg.load_from_ckpt == "best":
        ckpt = get_best_checkpoint_details(cfg.save_dir, best_checkpoint_name="_result_checkpoint_")[0]
    else:
        ckpt = get_latest_saved_file(cfg.save_dir, extension="pt", name_latest="latest_epoch")[0]
    assert ckpt, f"no checkpoint in {cfg.save_dir}"

    mod = importlib.import_module(cfg.main_runner, package=None)
    trainer = mod.Trainer(local_rank, cfg)  # loads the same checkpoint
    _, _, test_dl = trainer.get_only_dataloaders()
    model = getattr(trainer.model, "module", trainer.model)
    model.eval()
    tok = trainer.tokenizer
    P = trainer.pretext_length
    gen_params = {
        **cfg.gen_params,
        "eos_token_id": tok.eos_token_id,
        "bos_token_id": tok.bos_token_id,
        "pad_token_id": tok.pad_token_id,
    }
    meta = {
        "config": str(Path(params.config).resolve()),
        "save_dir": cfg.save_dir,
        "checkpoint": str(ckpt),
        "lm_name": cfg.lm_name,
        "new_token_length": len(tok) if getattr(cfg, "replacement_pickle", None) else None,
        "adaptor_params": {
            k: (list(map(int, v)) if hasattr(v, "__len__") and not isinstance(v, str) else v)
            for k, v in cfg.model_params.adaptor_params.to_dict().items()
        },
        "pretext_length": P,
        "gen_params": gen_params,
        "generate_kwargs": {"do_sample": False, "use_cache": False},
        "new_to_original_dict": trainer.new_to_original_dict,
        "apply_metric_splitter": bool(cfg.apply_metric_splitter),
        "append_string": cfg.append_string,
        "autocast_dtype": str(trainer.dtype),
        "sign_encoder_size_gb": (nbytes(model.sign_model) + nbytes(model.post_model)) / 1e9,
        "llm_size_gb_as_stored": nbytes(model.lang_model) / 1e9,
        "llm_dtype_as_stored": str(next(model.lang_model.parameters()).dtype),
    }

    batches, enc_times, gen_times, n = [], [], [], 0
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for i, batch in enumerate(test_dl):
            if max_batches is not None and i >= max_batches:
                break
            x = trainer.prep_batch(batch, isValid=True)
            mi = x["model_input"]
            bs = mi["text_ids"].shape[0]
            with torch.autocast(device_type="cuda", dtype=trainer.dtype):
                # identical to models/trial_models/test_stage2_model.py, generate=True
                t0 = sync_time()
                sign = model.sign_model(mi["frame_features"], max_len=mi["max_len"])
                post = model.post_model(
                    sign["enc_output"]["post_output"]["x"],
                    sign["enc_output"]["post_output"]["mask"],
                )
                t1 = sync_time()
                text_ids = mi["text_ids"][:, :P]
                gen = model.lang_model.generate(
                    input_ids=text_ids,
                    inputs_adaptors=post["x"],
                    adaptor_mask=post["mask"].bool(),
                    **meta["generate_kwargs"],
                    **gen_params,
                )
                t2 = sync_time()
            enc_times.append((t1 - t0, bs))
            gen_times.append((t2 - t1, bs))
            n += bs
            batches.append(
                {
                    "text_ids": text_ids.cpu(),
                    "adaptor_x": post["x"].cpu(),
                    "adaptor_mask": post["mask"].bool().cpu(),
                    "ref_ids": gen[:, P:].cpu(),
                    "sentences": list(x["targets"]["sentence"]),
                }
            )

    preds = [p for b in batches for p in decode(b["ref_ids"], tok, meta)]
    refs = [t for b in batches for t in targets(b["sentences"], meta)]
    meta["n_samples"] = n
    meta["n_batches"] = len(batches)
    meta["adaptor_x_dtype"] = str(batches[0]["adaptor_x"].dtype)
    meta["reference_scores"] = score(preds, refs)
    meta["reference_peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    meta["reference_enc_ms_per_sample"] = 1000 * sum(t for t, _ in enc_times) / n
    meta["reference_gen_ms_per_sample"] = 1000 * sum(t for t, _ in gen_times) / n
    if len(gen_times) > 1:
        meta["reference_gen_ms_per_sample_warm"] = (
            1000 * sum(t for t, _ in gen_times[1:]) / sum(b for _, b in gen_times[1:])
        )
    meta["torch_version"] = torch.__version__
    meta["gpu"] = torch.cuda.get_device_name()

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"meta": meta, "batches": batches}, out / "llm_inputs.pt")
    tok.save_pretrained(out / "tokenizer")
    (out / "dump_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps({k: v for k, v in meta.items() if k != "new_to_original_dict"}, indent=1, default=str))


if __name__ == "__main__":
    cfg = load_config(params.config)
    cfg.run = True
    cfg.load_from_ckpt = params.load_from_ckpt
    cfg.logger_name = ["text"]
    with idist.Parallel("nccl", nproc_per_node=None) as parallel:
        parallel.run(dump, cfg, params.out, params.max_batches)
