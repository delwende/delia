"""Build the religious tables (JW.org and Bible) in the same format as build_unified.py.

These sources are kept out of the main corpus on purpose: they are published as their own dataset
(delia-religious-text), on request, for non-commercial research only. The tables written here are read
by export_hf.py with --variant religious, exactly like the main tables.

Inputs
  JW.org Mooré-French pairs   chatgpt/<MT_v3>/RIGHTS_PERMISSION_REQUIRED/JW_PERMISSION_REQUIRED_unique_pairs_v3.csv
                              dataset-to-be-analyse/data/mos_fr/{train,val,test}.tsv and data/data.tsv
                              (the same verses in earlier splits; merged with the CSV, each pair kept once)
  Bible audio transcripts     the speech segments of DeliaCorpusDataScript that build_unified.py leaves out
                              (found through the app manifest and the file names)

Not in this first batch: the 1,737 Bible app pages (HTML), the Bible PDF and the audio files themselves.
Those need their own extraction and a separate audio export.

Outputs (in --out): pairs.jsonl, sentences.jsonl, lexicon.jsonl (empty, kept so export_hf.py reads the same
layout), build_report.json.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from build_unified import Tables, rows

MT_V3 = "chatgpt/SuiviVital_MT_v3_REBUILT_READY_RIGHTS_REVIEW"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True, help="the corpus folder (parent of dataset-to-be-analyse, sources, chatgpt)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    c = args.corpus
    dcds = c / "sources/DeliaCorpusDataScript"

    scripture = set()
    for m in rows(dcds / "data/apps/app_manifest.csv"):
        if "/osa/" in m["app_url"] or m["collection"] == "religious" or "fcbh" in m["app_url"]:
            scripture.add(m["app_id"].lower())
    t = Tables(scripture)

    # ---- JW.org verses (Mooré <-> French)
    for r in rows(c / MT_V3 / "RIGHTS_PERMISSION_REQUIRED/JW_PERMISSION_REQUIRED_unique_pairs_v3.csv"):
        t.add_pair("mos", "fra", r["moore"], r["french"], "jw_nwt")
        t.add_sentence("mos", r["moore"], "jw_nwt")
    data = c / "dataset-to-be-analyse/data"
    for path in [data / "mos_fr/train.tsv", data / "mos_fr/val.tsv", data / "mos_fr/test.tsv", data / "data.tsv"]:
        for r in rows(path, "\t"):
            if r.get("mos") and r.get("fr"):
                t.add_pair("mos", "fra", r["mos"], r["fr"], "jw_nwt")
                t.add_sentence("mos", r["mos"], "jw_nwt")

    # ---- Bible audio transcripts
    per = Counter()
    for lang in ("mos", "dyu", "ful", "gux", "fr", "en"):
        p = dcds / f"corpus/speech/{lang}/segments.csv"
        if not p.exists():
            continue
        for r in rows(p):
            if t.is_scripture(r.get("source_file", ""), r.get("app_url", ""), r.get("title", "")):
                code = {"fr": "fra", "en": "eng"}.get(lang, lang)
                t.add_sentence(code, r["text"], "bible_audio_transcripts")
                per[code] += 1

    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in (("pairs", t.pairs), ("sentences", t.sent), ("lexicon", t.lex)):
        with open(args.out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for rec in table.values():
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    report = {"units": {"pairs": len(t.pairs), "sentences": len(t.sent)},
              "rows_read_per_source": dict(sorted(t.seen.items())),
              "bible_audio_transcript_segments_per_language": dict(per),
              "left_out": dict(t.left_out),
              "not_in_this_batch": ["Bible app pages (html)", "Bible PDF", "audio files"]}
    (args.out / "build_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
