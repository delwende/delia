"""Build fine-tuning-ready train/validation/test JSONL for NLLB from the
Mooré<->French MT corpus (corpus/chatgpt/.../MT_READY).

Fine-tune facebook/nllb-200-distilled-600M on real Mooré<->French data while data collection continues
toward a model trained from scratch.

Combines stage1 (general sentences) and stage2 (health terminology) records
for the requested directions, maps each record's `source_lang`/`target_lang`
("mo"/"fr"/"en" in the source corpus) to the NLLB FLORES-200 code the model
actually expects, and writes one JSONL file per split.

Reads only from MT_READY/ — never RIGHTS_PERMISSION_REQUIRED/ (JW.org
content). That's true simply because this script only looks at MT_READY
paths, but it's asserted explicitly below as a second line of defense
against that changing by accident later.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

# MT_READY's own source_lang/target_lang values -> NLLB FLORES-200 codes.
# The corpus uses its own short codes (fr, mo, en), not ISO 639-3.
LANG_TO_FLORES = {
    "fr": "fra_Latn",
    "mo": "mos_Latn",
    "en": "eng_Latn",
}

DEFAULT_MT_READY_DIR = (
    Path(__file__).resolve().parents[3]
    / "corpus"
    / "chatgpt"
    / "SuiviVital_MT_v3_REBUILT_READY_RIGHTS_REVIEW"
    / "MT_READY"
)

# stage1 = general sentence MT; stage2_health = the health-domain adaptation
# layer. stage2_general_terminology is left out by default — tiny (154
# records) and not health-specific, add it explicitly with --extra-files if
# wanted.
DEFAULT_SOURCE_FILES = {
    "train": ["stage1_mo_fr_train.jsonl", "stage2_health_train.jsonl"],
    "validation": ["stage1_mo_fr_validation.jsonl", "stage2_health_validation.jsonl"],
    "test": ["stage1_mo_fr_test.jsonl", "stage2_health_test.jsonl"],
}


def load_records(path: Path, directions: set[str]) -> list[dict]:
    if "RIGHTS_PERMISSION_REQUIRED" in str(path):
        raise ValueError(
            f"Refusing to read {path}: rights-held content must never enter "
            "a training set."
        )
    records = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row["direction"] not in directions:
                continue
            src = row["source_lang"]
            tgt = row["target_lang"]
            if src not in LANG_TO_FLORES or tgt not in LANG_TO_FLORES:
                raise ValueError(
                    f"{path}:{line_no}: unmapped language code "
                    f"src={src!r} tgt={tgt!r} — extend LANG_TO_FLORES."
                )
            records.append(
                {
                    "id": row["id"],
                    "direction": row["direction"],
                    "src_lang": LANG_TO_FLORES[src],
                    "tgt_lang": LANG_TO_FLORES[tgt],
                    "source_text": row["source_text"],
                    "target_text": row["target_text"],
                    "training_stage": row["training_stage"],
                    "source_family": row["source_family"],
                    "quality": row.get("quality", ""),
                }
            )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mt-ready-dir",
        type=Path,
        default=DEFAULT_MT_READY_DIR,
        help="Path to the corpus's MT_READY/ directory.",
    )
    parser.add_argument(
        "--directions",
        default="mo-fr,fr-mo",
        help="Comma-separated directions to include (default: mo-fr,fr-mo, "
        "i.e. exactly what's deployed today — add mo-en,en-mo only if "
        "multi-task training with English is deliberately wanted).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
        help="Output directory for train.jsonl / validation.jsonl / test.jsonl.",
    )
    args = parser.parse_args()

    directions = set(d.strip() for d in args.directions.split(","))
    args.out.mkdir(parents=True, exist_ok=True)

    for split, filenames in DEFAULT_SOURCE_FILES.items():
        all_records = []
        for filename in filenames:
            path = args.mt_ready_dir / filename
            if not path.exists():
                print(f"  (skipping missing {path})")
                continue
            all_records.extend(load_records(path, directions))

        out_path = args.out / f"{split}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for rec in all_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        by_direction = Counter(r["direction"] for r in all_records)
        by_stage = Counter(r["training_stage"] for r in all_records)
        print(f"{split}: {len(all_records)} records -> {out_path}")
        print(f"  by direction: {dict(by_direction)}")
        print(f"  by stage: {dict(by_stage)}")


if __name__ == "__main__":
    main()
