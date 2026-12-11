"""Collect the per-variant results of eval_llm_fp8.py into results.csv and print a table."""
import csv
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
order = ["fp32", "none", "fp8_w", "fp8_w_all", "fp8_w8a8"]
rows = [json.loads((out / f"{v}.json").read_text()) for v in order if (out / f"{v}.json").exists()]
if not rows:
    sys.exit(f"no results in {out}")
cols = list(dict.fromkeys(k for r in rows for k in r))
with open(out / "results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)

ref = json.loads((out / "dump_meta.json").read_text())
show = ["bleu1", "bleu4", "rouge", "llm_size_gb", "peak_mem_gb", "gen_ms_per_sample_warm",
        "compress_time_s", "quantized_linear_layers", "same_as_reference"]
print(f"checkpoint: {ref['checkpoint']}")
print(f"original pipeline ({ref['torch_version']}, LLM {ref['llm_dtype_as_stored']}): "
      f"{ref['reference_scores']}, peak {ref['reference_peak_mem_gb']:.2f} GB incl. sign encoder, "
      f"sign encoder {ref['reference_enc_ms_per_sample']:.1f} ms/sample, "
      f"{ref['sign_encoder_size_gb']:.3f} GB")
print(f"{'variant':10}" + "".join(f"{c[:14]:>15}" for c in show))
for r in rows:
    print(f"{r['variant']:10}" + "".join(
        f"{r.get(c, float('nan')):15.3f}" if isinstance(r.get(c), (int, float)) else f"{'-':>15}"
        for c in show))
