"""Evaluate a model (baseline pretrained NLLB, or a fine-tuned checkpoint
from train_nllb.py) on the frozen test split — read-only, never trains on
it. Reports chrF++/BLEU overall, per direction, and separately for the
stage2 health-terminology subset, since terminology accuracy is the
specific thing the sovereignty strategy's evaluation criteria call out for
the health domain.

Usage:
    python evaluate.py --model facebook/nllb-200-distilled-600M   # baseline
    python evaluate.py --model checkpoints/best                   # fine-tuned
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import sacrebleu
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@torch.no_grad()
def translate_batch(model, tokenizer, texts, src_lang, tgt_lang, device, max_length=128):
    tokenizer.src_lang = src_lang
    inputs = tokenizer(
        texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length
    ).to(device)
    tgt_id = tokenizer.convert_tokens_to_ids(tgt_lang)
    output = model.generate(**inputs, forced_bos_token_id=tgt_id, max_new_tokens=max_length)
    return tokenizer.batch_decode(output, skip_special_tokens=True)


def score(hyps, refs):
    chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2)
    bleu = sacrebleu.corpus_bleu(hyps, [refs])
    return {"chrf++": round(chrf.score, 2), "bleu": round(bleu.score, 2), "n": len(hyps)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="HF model id or local checkpoint path.")
    parser.add_argument("--test-file", type=Path, default=Path(__file__).parent / "data" / "test.jsonl")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {args.model} on {device} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model).to(device)
    model.eval()

    records = load_jsonl(args.test_file)

    # Group by (direction, training_stage) so each language direction and
    # each stage (general vs. health terminology) gets its own score —
    # averaging them together would hide exactly the gap that matters.
    groups = defaultdict(list)
    for r in records:
        groups[(r["direction"], r["training_stage"])].append(r)

    all_hyps, all_refs = [], []
    print(f"\n{'direction':<10} {'stage':<28} {'n':>5}  {'chrF++':>8}  {'BLEU':>6}")
    for (direction, stage), group in sorted(groups.items()):
        hyps = []
        for i in range(0, len(group), args.batch_size):
            batch = group[i : i + args.batch_size]
            hyps.extend(
                translate_batch(
                    model,
                    tokenizer,
                    [r["source_text"] for r in batch],
                    batch[0]["src_lang"],
                    batch[0]["tgt_lang"],
                    device,
                )
            )
        refs = [r["target_text"] for r in group]
        result = score(hyps, refs)
        print(f"{direction:<10} {stage:<28} {result['n']:>5}  {result['chrf++']:>8}  {result['bleu']:>6}")
        all_hyps.extend(hyps)
        all_refs.extend(refs)

    overall = score(all_hyps, all_refs)
    print(f"\n{'OVERALL':<10} {'':<28} {overall['n']:>5}  {overall['chrf++']:>8}  {overall['bleu']:>6}")


if __name__ == "__main__":
    main()
