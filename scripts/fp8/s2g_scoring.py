"""Decoding and scoring of generated token ids exactly as the trainer's autoregressive
metrics (`ableu`, `arouge` in trainer/complete_translation_trainer.py) do it, so that
the split FP8 evaluation (dump_llm_inputs.py in env sign2gpt, eval_llm_fp8.py in env
sign2gpt-fp8) gives the same numbers as scripts/phoenix2014t/eval_stage2.py."""
import torch

from metrics.bleu_score import BLEUScore
from metrics.rouge_score import RougeMetric


def decode(output_ids, tokenizer, meta):
    """Generated ids (without the pretext) -> prediction strings, as in the trainer."""
    preds = []
    for pred in output_ids:
        pred = torch.as_tensor(pred).cpu()
        eos = torch.where(pred == tokenizer.eos_token_id)[0]
        if len(eos) > 0:
            pred = pred[: eos[0]]
        p = tokenizer.decode(pred, skip_special_tokens=True)
        for k, v in meta["new_to_original_dict"].items():
            p = p.replace(k, v)
        preds.append(" ".join(list(p)) if meta["apply_metric_splitter"] else p)
    return [p + meta["append_string"] for p in preds]


def targets(sentences, meta):
    if meta["apply_metric_splitter"]:
        return [" ".join(list(s)) for s in sentences]
    return [s + meta["append_string"] for s in sentences]


def score(preds, refs):
    """Corpus BLEU-1..4 (summed n-gram counts) and the mean sentence ROUGE-L, x100."""
    bleu, rouge = BLEUScore(), RougeMetric()
    bleu.reset()
    rouge.reset()
    bleu.update((preds, refs))
    rouge.update((preds, refs))
    return {**bleu.compute(), "rouge": rouge.compute()}
