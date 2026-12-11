"""Post-training FP8 (e4m3) quantization of the XGLM language model with real FP8
storage (torchao), the same variants as in SpaMo (spamo/fp8_quant.py there):

  fp32       the LLM as Sign2GPT stores and evaluates it: fp32 weights, bf16 autocast
  none       bf16 weights (the baseline the FP8 variants are compared against)
  fp8_w      weight-only: every XGLM linear layer except lm_head is stored in FP8 with
             one scale per output channel and dequantized for the matmul (bf16 compute)
  fp8_w_all  fp8_w + lm_head and the token embedding (tied in XGLM) in FP8: one FP8
             matrix with one scale per vocabulary row serves both
  fp8_w8a8   weights as fp8_w, and the inputs of those layers quantized to FP8 at run
             time with one scale per token, so the matmuls run as FP8 GEMMs on the GPU

Differences to SpaMo:
- LoRA is not merged. XGLM's q/k/v projections are shared by the self-attention (with
  its LoRA) and the gated cross-attention to the sign features (with the adaptor LoRA),
  so folding either LoRA into the shared weights would change the other path. Both
  LoRAs, the adaptor gates and the layer norms stay bf16; only the pretrained XGLM
  weights are quantized.
- lm_head and the token embedding are one tied matrix (256k x 2048, about 30% of XGLM).

Needs PyTorch >= 2.4 and torchao (env sign2gpt-fp8, see Batch/fp8_llm_eval.sbatch);
the training env (PyTorch 2.3) cannot run it.
"""
import time

import torch
from torch import nn

FP8 = torch.float8_e4m3fn
VARIANTS = ("fp32", "none", "fp8_w", "fp8_w_all", "fp8_w8a8")
SCALE_LB = 1e-12  # lower bound on max|row| for per-row scales (activations, lm_head)
SKIP = ("adaptor", "lora")  # Sign2GPT's trained modules stay bf16


class FP8TiedEmbedding(nn.Module):
    """Token embedding that reads its rows from the FP8 lm_head weight (a torchao
    Float8Tensor with one scale per vocabulary row), so the tied matrix is stored once.
    Only the looked-up rows are dequantized; torchao's own embedding op would
    dequantize the whole 256k x 2048 matrix at every call."""

    def __init__(self, lm_head: nn.Linear, padding_idx, out_dtype):
        super().__init__()
        # a plain attribute, not a submodule: the storage belongs to (and is counted
        # with) lm_head
        object.__setattr__(self, "_lm_head", lm_head)
        self.num_embeddings, self.embedding_dim = lm_head.weight.shape
        self.padding_idx = padding_idx
        self.out_dtype = out_dtype

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        w = self._lm_head.weight
        rows = w.qdata.view(torch.uint8)[ids].view(FP8).float() * w.scale[ids]
        return rows.to(self.out_dtype)


def _linear_filter(include_lm_head: bool):
    def keep(module, fqn):
        return (
            isinstance(module, nn.Linear)
            and not any(s in fqn for s in SKIP)
            and (include_lm_head or "lm_head" not in fqn)
        )

    return keep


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
    if variant == "fp32":
        return stats
    lm.to(torch.bfloat16)
    if variant == "none":
        return stats

    from torchao.quantization import (
        Float8DynamicActivationFloat8WeightConfig,
        Float8WeightOnlyConfig,
        PerRow,
        quantize_,
    )

    if variant == "fp8_w8a8":
        # activation_value_lb: torchao's per-token scale is max|row| / 448 with no lower
        # bound, so an all-zero row (e.g. a padded position) gets scale 0 and turns into
        # NaN (0/0)
        config = Float8DynamicActivationFloat8WeightConfig(
            granularity=PerRow(), activation_value_lb=SCALE_LB
        )
    else:
        config = Float8WeightOnlyConfig()  # one scale per output channel

    keep = _linear_filter(include_lm_head=False)
    names = [n for n, m in lm.named_modules() if keep(m, n)]
    # a per-row scale of an all-zero row is 0 and gives NaN (0/0); torchao's weight
    # quantization has no lower bound, so make sure there are no such rows
    zero_rows = {n: int((m.weight.abs().amax(1) == 0).sum()) for n, m in lm.named_modules() if keep(m, n)}
    assert not any(zero_rows.values()), {n: z for n, z in zero_rows.items() if z}
    emb = lm.get_input_embeddings()
    tied = lm.lm_head.weight is emb.weight
    quantize_(lm, config, filter_fn=keep)
    stats["quantized_linear_layers"] = len(names)

    if variant == "fp8_w_all":
        from torchao.quantization import Float8Tensor

        assert tied, "expected XGLM's lm_head to be tied to the token embedding"
        w = lm.lm_head.weight
        stats["lm_head_zero_rows"] = int((w.abs().amax(1) == 0).sum())  # padding token
        # as Float8WeightOnlyConfig (one scale per vocabulary row), plus the lower bound
        # on the scale: the padding row of the tied embedding is all zero
        lm.lm_head.weight = nn.Parameter(
            Float8Tensor.from_hp(w.detach(), float8_dtype=FP8, granularity=PerRow(),
                                 hp_value_lb=SCALE_LB),
            requires_grad=False,
        )
        lm.set_input_embeddings(FP8TiedEmbedding(lm.lm_head, emb.padding_idx, w.dtype))
        stats["quantized_linear_layers"] += 1
    return stats


def compress(lm: nn.Module, variant: str) -> dict:
    """Cast and quantize the LLM (already on the GPU); times the step on the GPU."""
    n_params = sum(p.numel() for p in lm.parameters())  # tied matrix counted once
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    stats = quantize_xglm(lm, variant)
    torch.cuda.synchronize()
    stats["compress_time_s"] = time.perf_counter() - t0
    stats["llm_size_gb"] = model_bytes(lm) / 1e9
    stats["llm_params_m"] = n_params / 1e6
    return stats
