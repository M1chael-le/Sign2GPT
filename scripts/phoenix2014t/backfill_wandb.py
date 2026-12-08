"""Backfill a finished training run from its SLURM .out log (text logger) into wandb.

The text logger pprints python dicts: per-iteration losses (with `global_step`), and
per-epoch train/valid/valid_test metrics after a `TRAINER <epoch>` line. Each dict is
logged at its global_step; epoch-level dicts are logged at the last global_step seen
and carry an `epoch` field. System metrics (GPU memory etc.) were never recorded, so
only the static SLURM job feedback is attached to the run summary.

Usage:
  python scripts/phoenix2014t/backfill_wandb.py --log <slurm.out> --name <run name> \
      --project sign2gpt [--eval_log <eval slurm.out>] [--dry_run]
"""
from argparse import ArgumentParser
import ast
import math
import re
from pathlib import Path

parser = ArgumentParser()
parser.add_argument("--log", required=True)
parser.add_argument("--name", required=True)
parser.add_argument("--project", default="sign2gpt")
parser.add_argument("--entity", default=None)
parser.add_argument("--group", default=None)
parser.add_argument("--tags", nargs="*", default=[])
parser.add_argument("--eval_log", default=None, help="eval_stage2 log; its RESULTS go into the summary")
parser.add_argument("--dry_run", action="store_true")
parser.add_argument("--config_only", default=None, metavar="RUN_ID", help="only add the job/eval info to the config of an existing run")
args = parser.parse_args()

TENSOR = re.compile(r"tensor\(([^,()]+)(?:,[^()]*)?\)")


def parse_dict(text):
    text = TENSOR.sub(r"\1", text)
    text = re.sub(r"\bnan\b", "None", text)
    text = re.sub(r"\binf\b", "1e999", text)
    return ast.literal_eval(text)


def iter_dicts(lines):
    """Yields ('trainer', epoch) markers and parsed top-level dicts, in log order."""
    buf, depth = [], 0
    for line in lines:
        if not buf:
            m = re.match(r"^TRAINER (\d+)$", line)
            if m:
                yield "trainer", int(m.group(1))
                continue
            if not line.startswith("{"):
                continue
        buf.append(line)
        depth += line.count("{") - line.count("}")
        if depth == 0:
            try:
                yield "dict", parse_dict("\n".join(buf))
            except (ValueError, SyntaxError):
                yield "bad", "\n".join(buf)[:200]
            buf = []


def clean(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            for k2, v2 in v.items():
                out[f"{k}_{k2}"] = v2
        else:
            out[k] = v
    return {k: v for k, v in out.items() if isinstance(v, (int, float)) and v is not None and not (isinstance(v, float) and math.isnan(v))}


def job_feedback(text):
    info = {}
    m = re.search(r"^(NVIDIA[^,\n]+), (\d+) MiB", text, re.M)
    if m:
        info["gpu_name"], info["gpu_memory_total_mib"] = m.group(1), int(m.group(2))
    for key, pat in {
        "slurm_job_id": r"^Job ID: (\d+)",
        "slurm_node": r"^NodeName=(\S+)",
        "slurm_wall_clock": r"^Job Wall-clock time: (\S+)",
        "slurm_cpu_efficiency": r"^CPU Efficiency: ([\d.]+)%",
        "slurm_host_ram_used_gb": r"^Memory Utilized: ([\d.]+) GB",
        "slurm_state": r"^State: (\w+)",
    }.items():
        m = re.search(pat, text, re.M)
        if m:
            info[key] = m.group(1)
    return info


def eval_results(path):
    text = Path(path).read_text(encoding="utf-8")
    out = {}
    for split, block in re.findall(r"^\[(dev|test)\]\n(\{.*?\})\n", text, re.M | re.S):
        for k, v in clean(parse_dict(block)).items():
            out[f"final_beam_eval/{split}/{k.split('/', 1)[1]}"] = v
    return out


text = Path(args.log).read_text(encoding="utf-8", errors="replace")
records, step, epoch, bad = [], 0, 0, 0
for kind, val in iter_dicts(text.splitlines()):
    if kind == "trainer":
        epoch = val
        continue
    if kind == "bad":
        bad += 1
        continue
    d = clean(val)
    if "global_step" in d:  # per-iteration losses / gradient norm
        step = int(d.pop("global_step"))
        records.append((step, {f"iter/{k}": v for k, v in d.items()}))
    else:  # epoch-level: train/*, valid/*, valid_test/*, train/lr_*
        d = {k: v for k, v in d.items() if "/" in k}  # drop unprefixed bleu duplicates
        d.pop("epoch", None)
        if d:
            records.append((step, {**d, "epoch": epoch}))

summary = job_feedback(text)
if args.eval_log:
    summary.update(eval_results(args.eval_log))

keys = sorted({k for _, r in records for k in r})
print(f"{args.log}: {len(records)} records, last step {step}, last epoch {epoch}, {bad} unparsable dicts")
print("metrics:", keys)
print("summary:", summary)
if args.dry_run:
    raise SystemExit

import wandb

# Job info and final eval scores go into the run config (shown in the runs table).
# Note: the server can take a few minutes before config/summary changes show up in the API.
settings = wandb.Settings(x_disable_stats=True, x_disable_meta=True)  # don't record this machine's stats
config = {"source_log": str(args.log), **summary}
if args.config_only:
    run = wandb.init(project=args.project, entity=args.entity, id=args.config_only, resume="must", settings=settings)
    run.config.update(config, allow_val_change=True)
    run.finish()
    raise SystemExit

run = wandb.init(
    project=args.project, entity=args.entity, name=args.name, group=args.group,
    tags=args.tags + ["backfilled"], job_type="train", config=config, settings=settings,
)
wandb.define_metric("epoch")
for prefix in ["train/*", "valid/*", "valid_test/*"]:
    wandb.define_metric(prefix, step_metric="epoch")
for s, r in records:
    wandb.log(r, step=s)
run.save(str(args.log), base_path=str(Path(args.log).parent), policy="now")
if args.eval_log:
    run.save(str(args.eval_log), base_path=str(Path(args.eval_log).parent), policy="now")
run.finish()
