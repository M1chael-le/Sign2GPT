"""Step 2 of the FP8 evaluation (env sign2gpt-fp8: PyTorch 2.12, torchao 0.18, the same
FP8 stack as SpaMo's FP8 evaluation): evaluate one quantization variant of the XGLM
language model on the sign features saved by dump_llm_inputs.py.

Rebuilds the LLM with Sign2GPT's own XGLM class and loads its weights (pretrained
XGLM, adaptors, LoRA) from the stage 2 checkpoint, quantizes it (models/model_utils/
fp8_quant.py) and generates on the saved test batches with the same beam search and
bf16 autocast as the trainer, then scores with the trainer's metrics. Measures, like
SpaMo: LLM size, weights on the GPU, peak GPU memory, generation time, compression time.
One variant per process, so the memory statistics are not mixed.
"""
from argparse import ArgumentParser
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from transformers import AutoTokenizer

from models.huggingface.modeling_xglm import XGLMForCausalLM
from models.model_utils import fp8_quant
from s2g_scoring import decode, score, targets

parser = ArgumentParser()
parser.add_argument("--dump", required=True, help="output directory of dump_llm_inputs.py")
parser.add_argument("--variant", required=True, choices=fp8_quant.VARIANTS)
parser.add_argument("--max_batches", type=int, default=None)
params = parser.parse_args()


def load_llm(meta):
    lm = XGLMForCausalLM.from_pretrained(meta["lm_name"])  # casts itself to bf16, as in the trainer
    if meta["new_token_length"] is not None:
        lm.resize_token_embeddings(meta["new_token_length"])
    lm.init_adaptor(**meta["adaptor_params"])
    sd = torch.load(meta["checkpoint"], map_location="cpu", weights_only=False)["model"]
    sub = {}
    for k, v in sd.items():
        k = k.removeprefix("module.")
        if k.startswith("lang_model."):
            sub[k.removeprefix("lang_model.")] = v
    del sd
    missing, unexpected = lm.load_state_dict(sub, strict=False)
    assert not unexpected, unexpected
    assert set(missing) <= {"lm_head.weight"}, missing  # tied to the embedding
    assert lm.lm_head.weight is lm.get_input_embeddings().weight
    return lm.eval()


def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


def main():
    torch.manual_seed(0)
    out_dir = Path(params.dump)
    data = torch.load(out_dir / "llm_inputs.pt", weights_only=False)
    meta, batches = data["meta"], data["batches"]
    if params.max_batches is not None:
        batches = batches[: params.max_batches]
    tok = AutoTokenizer.from_pretrained(out_dir / "tokenizer")
    P = meta["pretext_length"]
    dev = torch.device("cuda")

    lm = load_llm(meta).to(dev)
    stats = fp8_quant.compress(lm, params.variant)
    print(f"Compression {params.variant}: {stats}", flush=True)

    torch.cuda.synchronize()
    stats["weights_on_gpu_gb"] = torch.cuda.memory_allocated() / 1e9
    torch.cuda.reset_peak_memory_stats()
    t_test = sync_time()
    gen_times, ids = [], []
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for b in batches:
            text_ids = b["text_ids"].to(dev)
            x = b["adaptor_x"].to(dev)
            mask = b["adaptor_mask"].to(dev)
            t0 = sync_time()
            out = lm.generate(
                input_ids=text_ids,
                inputs_adaptors=x,
                adaptor_mask=mask,
                **meta["generate_kwargs"],
                **meta["gen_params"],
            )
            gen_times.append((sync_time() - t0, text_ids.shape[0]))
            ids.append(out[:, P:].cpu())
    preds = [p for o in ids for p in decode(o, tok, meta)]
    stats["test_time_s"] = sync_time() - t_test
    stats["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    stats["peak_reserved_gb"] = torch.cuda.max_memory_reserved() / 1e9

    n = sum(bs for _, bs in gen_times)
    stats["n_samples"] = n
    stats["gen_time_s"] = sum(t for t, _ in gen_times)
    stats["gen_ms_per_sample"] = 1000 * stats["gen_time_s"] / n
    if len(gen_times) > 1:  # without the first batch (CUDA/cuBLAS warm-up)
        stats["gen_ms_per_sample_warm"] = (
            1000 * sum(t for t, _ in gen_times[1:]) / sum(bs for _, bs in gen_times[1:])
        )

    refs = [t for b in batches for t in targets(b["sentences"], meta)]
    stats.update(score(preds, refs))
    # how many predictions equal the original pipeline's (training env, PyTorch 2.3)
    ref_preds = [p for b in batches for p in decode(b["ref_ids"], tok, meta)]
    stats["same_as_reference"] = sum(a == r for a, r in zip(preds, ref_preds)) / n
    stats["variant"] = params.variant
    stats["checkpoint"] = meta["checkpoint"]
    stats["sign_encoder_size_gb"] = meta["sign_encoder_size_gb"]
    stats["torch_version"] = torch.__version__
    stats["gpu"] = torch.cuda.get_device_name()
    stats["slurm_job"] = os.environ.get("SLURM_JOB_ID", "")

    (out_dir / f"{params.variant}.json").write_text(json.dumps(stats, indent=1))
    (out_dir / f"{params.variant}_predictions.txt").write_text(
        "".join(f"{p}\t{r}\n" for p, r in zip(preds, refs))
    )
    print(f"RESULT {params.variant}: " + json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
