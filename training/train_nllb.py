"""Fine-tune facebook/nllb-200-distilled-600M on the prepared mo<->fr data
(run prepare_data.py first). Meant for a GPU machine.

GPU note: fine-tuning needs a GPU with enough free memory; stop any other model server on the same GPU first.

NLLB fine-tuning quirk this script relies on: the tokenizer has no separate
"encode as target language" mode — you tokenize the target text the same
way as the source, just with `tokenizer.src_lang` temporarily set to the
*target* language code first. That's not a bug in this script; it's how
NLLB/M2M100-family tokenizers actually work.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import sacrebleu
import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

MODEL_NAME = "facebook/nllb-200-distilled-600M"
MAX_LENGTH = 128


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_encode_fn(tokenizer):
    def encode(example):
        tokenizer.src_lang = example["src_lang"]
        model_inputs = tokenizer(
            example["source_text"], max_length=MAX_LENGTH, truncation=True
        )
        # Target text is tokenized with the tokenizer pointed at the
        # *target* language — see module docstring.
        tokenizer.src_lang = example["tgt_lang"]
        labels = tokenizer(
            example["target_text"], max_length=MAX_LENGTH, truncation=True
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return encode


def build_compute_metrics(tokenizer):
    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]
        preds = np.where(preds != -100, preds, tokenizer.pad_token_id)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        chrf = sacrebleu.corpus_chrf(
            decoded_preds, [decoded_labels], word_order=2  # chrF++
        )
        bleu = sacrebleu.corpus_bleu(decoded_preds, [decoded_labels])
        return {"chrf++": chrf.score, "bleu": bleu.score}

    return compute_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "checkpoints")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="Cap training examples — useful for a smoke test before a full run.",
    )
    args = parser.parse_args()

    train_records = load_jsonl(args.data_dir / "train.jsonl")
    val_records = load_jsonl(args.data_dir / "validation.jsonl")
    if args.max_train_samples:
        train_records = train_records[: args.max_train_samples]

    print(f"train: {len(train_records)}  validation: {len(val_records)}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    from datasets import Dataset

    train_ds = Dataset.from_list(train_records).map(
        build_encode_fn(tokenizer), remove_columns=train_records[0].keys()
    )
    val_ds = Dataset.from_list(val_records).map(
        build_encode_fn(tokenizer), remove_columns=val_records[0].keys()
    )

    collator = DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=0.05,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        predict_with_generate=True,
        generation_max_length=MAX_LENGTH,
        load_best_model_at_end=True,
        metric_for_best_model="chrf++",
        greater_is_better=True,
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        report_to=[],
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        processing_class=tokenizer,
        compute_metrics=build_compute_metrics(tokenizer),
    )

    trainer.train()
    trainer.save_model(str(args.output_dir / "best"))
    tokenizer.save_pretrained(str(args.output_dir / "best"))
    print(f"Saved fine-tuned model to {args.output_dir / 'best'}")


if __name__ == "__main__":
    main()
