"""Post-training FP8 (e4m3) weight-only quantization of the XGLM language model with
real FP8 storage (torchao), as in SpaMo (spamo/fp8_quant.py there):

  none   the LLM as Sign2GPT stores and evaluates it (the baseline): XGLM in bf16
         (Sign2GPT's XGLM class casts itself in __init__), adaptors and LoRA in fp32
         (added afterwards), bf16 autocast
  fp8_w  weight-only: every pretrained XGLM linear layer (q, k, v, out, fc1, fc2) is
         stored in FP8 with one fp32 scale per output channel and dequantized for the
         matmul (bf16 compute); lm_head / the token embedding (tied), layer norms,
         adaptors and LoRA stay as stored

Difference to SpaMo: LoRA is not merged. XGLM's q/k/v projections are shared by the
self-attention (with its LoRA) and the gated cross-attention to the sign features (with
the adaptor LoRA), so folding either LoRA into the shared weights would change the
other path.

Needs PyTorch >= 2.4 and torchao (env sign2gpt-fp8, see Batch/fp8_llm_eval.sbatch);
the training env (PyTorch 2.3) cannot run it.
"""
import time

import torch
from torch import nn

VARIANTS = ("none", "fp8_w")
SKIP = ("adaptor", "lora", "lm_head")  # Sign2GPT's trained modules and lm_head stay as stored


def _linear_filter(module, fqn):
    return isinstance(module, nn.Linear) and not any(s in fqn for s in SKIP)


def tensor_bytes(t: torch.Tensor) -> int:
    """Bytes a tensor really occupies; quantized torchao tensors count their inner
    tensors (FP8 data + scales), not numel x the dtype they present to the outside."""
    if hasattr(t, "__tensor_flatten__"):
        names, _ = t.__tensor_flatten__()
        return sum(tensor_bytes(getattr(t, n)) for n in names)
    return t.numel() * t.element_size()


def model_bytes(module: nn.Module) -> int:
    # parameters()/buffers() skip duplicates, so the tied embedding/lm_head counts once
    return sum(tensor_bytes(t) for t in [*module.parameters(), *module.buffers()])


@torch.no_grad()
def quantize_xglm(lm: nn.Module, variant: str) -> dict:
    """Quantize Sign2GPT's XGLMForCausalLM (models/huggingface/modeling_xglm.py) in
    place; returns statistics."""
    assert variant in VARIANTS, variant
    n_linear = sum(isinstance(m, nn.Linear) for m in lm.modules())
    stats = {"linear_layers": n_linear, "quantized_linear_layers": 0}
    if variant == "none":
        return stats

    from torchao.quantization import Float8WeightOnlyConfig, quantize_

    names = [n for n, m in lm.named_modules() if _linear_filter(m, n)]
    # a per-row scale of an all-zero row is 0 and gives NaN (0/0); torchao's weight
    # quantization has no lower bound, so make sure there are no such rows
    zero_rows = {n: int((m.weight.abs().amax(1) == 0).sum())
                 for n, m in lm.named_modules() if _linear_filter(m, n)}
    assert not any(zero_rows.values()), {n: z for n, z in zero_rows.items() if z}
    quantize_(lm, Float8WeightOnlyConfig(), filter_fn=_linear_filter)  # per output channel
    stats["quantized_linear_layers"] = len(names)
    return stats


def compress(lm: nn.Module, variant: str) -> dict:
    """Quantize the LLM (already on the GPU); times the step on the GPU."""
    n_params = sum(p.numel() for p in lm.parameters())  # tied matrix counted once
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    stats = quantize_xglm(lm, variant)
    torch.cuda.synchronize()
    stats["compress_time_s"] = time.perf_counter() - t0
    stats["llm_size_gb"] = model_bytes(lm) / 1e9
    stats["llm_params_m"] = n_params / 1e6
    return stats
