"""Post-training FP8 (e4m3) weight-only quantization with real FP8 storage.

Same scheme and arithmetic as torchao's Float8WeightOnlyConfig (used for SpaMo), written
out here because torchao needs a newer PyTorch than Sign2GPT's environment (2.3):
  - one scale per output channel: s = max|row| / 448 (computed in the weight's dtype,
    stored as fp32)
  - stored weight: fp8_e4m3(clamp(w / s, -448, 448)), 1 byte per weight
  - forward: dequantize (fp8 -> fp32, x s -> the weight's original dtype), then a normal
    matmul in that dtype (bf16 for Sign2GPT's XGLM)
No retraining and no calibration data.

For the stage 2 LLM, the trained adaptor/LoRA layers and lm_head (tied to the token
embedding) stay as they are; the pretrained XGLM linear layers (q, k, v, out, fc1, fc2)
are quantized. LoRA cannot be merged first: q/k/v are shared by the self-attention (with
its LoRA) and the gated cross-attention to the sign features (with the adaptor LoRA).
"""
import torch
from torch import nn

FP8 = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8).max  # 448
SKIP = ("adaptor", "lora", "lm_head")


class FP8Linear(nn.Module):
    """nn.Linear whose weight is stored in FP8 with one fp32 scale per output channel."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        w = linear.weight.detach()
        self.out_dtype = w.dtype
        self.in_features, self.out_features = linear.in_features, linear.out_features
        # as torchao (_choose_scale_float8): max and division in the weight's dtype,
        # then fp32
        scale = (w.abs().amax(dim=1, keepdim=True) / FP8_MAX).float()
        q = (w.float() / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8)
        self.register_buffer("qweight", q)
        self.register_buffer("scale", scale)
        self.bias = linear.bias  # kept as it is (None in XGLM's attention)

    def forward(self, x):
        # as torchao's weight-only linear (_float8_addmm_impl): matmul with the
        # dequantized weight, bias added separately
        w = (self.qweight.float() * self.scale).to(self.out_dtype)
        out = torch.matmul(x, w.t())
        return out + self.bias if self.bias is not None else out

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, fp8_e4m3 per-channel"


def tensor_bytes(module: nn.Module) -> int:
    # parameters()/buffers() skip duplicates, so the tied embedding/lm_head counts once
    return sum(t.numel() * t.element_size() for t in [*module.parameters(), *module.buffers()])


@torch.no_grad()
def quantize_fp8_weights(model: nn.Module, skip=SKIP) -> dict:
    """Replace every nn.Linear whose name contains none of `skip` by an FP8Linear, in
    place. Returns the number of quantized layers and weights."""
    targets = [
        (name, m) for name, m in model.named_modules()
        if isinstance(m, nn.Linear) and not any(s in name for s in skip)
    ]
    # a per-row scale of an all-zero row would be 0 and give NaN (0/0)
    zero = {n: int((m.weight.abs().amax(1) == 0).sum()) for n, m in targets}
    assert not any(zero.values()), {n: z for n, z in zero.items() if z}
    for name, m in targets:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, FP8Linear(m))
    return {
        "linear_layers": sum(isinstance(m, (nn.Linear, FP8Linear)) for m in model.modules()),
        "quantized_linear_layers": len(targets),
        "quantized_params": sum(m.weight.numel() for _, m in targets),
    }
