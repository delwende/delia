"""Export the unified text corpus as a Hugging Face dataset folder (parquet + card + stats).

Reads the tables written by build_unified.py and writes a folder you can push as-is:

  README.md                   the dataset card (YAML configs, sources table, how it was built)
  pairs/<src>-<tgt>/{train,validation,test}-00000-of-00001.parquet
  lexicon/<lang>/train-00000-of-00001.parquet
  sentences/<lang>/{train,validation,test}-00000-of-00001.parquet
  stats/summary.csv           rows per config and split
  stats/sources.csv           rows per source
  scripts/                    the tools that built it

Splits are decided by the local-language text (a stable hash of its normalised form), so the
same Mooré sentence lands in the same split in every config and layer, and a test sentence can
never appear in train through another pair or layer. Mooré sentences that sat in the earlier
frozen MT_READY validation/test sets keep that role, so results stay comparable with earlier runs.
"""
import argparse
import csv
import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_unified import norm  # the same normalisation the unified tables were built with

SPLIT_TEST, SPLIT_VAL = 30, 60  # per mille: 3% test, 3% validation
MIN_ROWS_TO_SPLIT = 1000
LANGS = {"mos": "Mooré", "dyu": "Dioula", "ful": "Fulfulde", "bam": "Bambara", "gux": "Gulmancema",
         "fra": "French", "eng": "English"}
MT_LANG = {"mo": "mos", "fr": "fra", "en": "eng"}


def bucket(lang: str, key: str) -> int:
    return int(hashlib.sha1(f"{lang}|{key}".encode("utf-8")).hexdigest()[:8], 16) % 1000


def frozen_keys(mt_ready: Path) -> tuple[set, set]:
    """Mooré-side keys of the earlier frozen validation and test sets."""
    val, test = set(), set()
    for p in sorted(mt_ready.glob("*_validation.jsonl")) + sorted(mt_ready.glob("*_test.jsonl")):
        target = val if p.name.endswith("_validation.jsonl") else test
        for line in open(p, encoding="utf-8"):
            d = json.loads(line)
            for text, lang in ((d["source_text"], d["source_lang"]), (d["target_text"], d["target_lang"])):
                if lang == "mo":
                    target.add(norm(text))
    return val, test


def split_of(lang: str, key: str, fval: set, ftest: set) -> str:
    if lang == "mos":
        if key in ftest:
            return "test"
        if key in fval:
            return "validation"
    b = bucket(lang, key)
    return "test" if b < SPLIT_TEST else "validation" if b < SPLIT_VAL else "train"


def write(path: Path, rows: list[dict], schema: pa.Schema):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, compression="zstd")


def rid(*parts) -> str:
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--unified", type=Path, required=True, help="folder with pairs.jsonl, lexicon.jsonl, sentences.jsonl")
    ap.add_argument("--mt-ready", type=Path, required=True, help="MT_READY folder holding the frozen validation/test sets")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tools", type=Path, required=True, help="corpus_tools folder, copied into scripts/")
    ap.add_argument("--repo-id", default=None, help="default: aikinggroup/delia-corpus-text, or aikinggroup/delia-religious-text with --variant religious")
    ap.add_argument("--variant", choices=["text", "religious"], default="text",
                    help="text = the main corpus; religious = the JW.org and Bible tables from build_religious.py (its own dataset)")
    args = ap.parse_args()
    args.repo_id = args.repo_id or ("aikinggroup/delia-religious-text" if args.variant == "religious" else "aikinggroup/delia-corpus-text")

    if args.out.exists():
        shutil.rmtree(args.out)
    fval, ftest = frozen_keys(args.mt_ready)
    summary, sources = [], Counter()
    configs = []  # (config_name, {split: path})

    # ---- pairs
    schema = pa.schema([("id", pa.string()), ("src_lang", pa.string()), ("tgt_lang", pa.string()), ("src", pa.string()),
                        ("tgt", pa.string()), ("level", pa.string()), ("sources", pa.list_(pa.string()))])
    groups = defaultdict(list)
    per_lang = Counter()
    for line in open(args.unified / "pairs.jsonl", encoding="utf-8"):
        d = json.loads(line)
        groups[f"{d['src_lang']}-{d['tgt_lang']}"].append(d)
        per_lang[d["src_lang"]] += 1
    # a language is split in every layer or in none, so a held-out sentence cannot reach train through another layer
    splittable = {lang for lang, n in per_lang.items() if n >= MIN_ROWS_TO_SPLIT}
    for pair, items in sorted(groups.items()):
        by_split = defaultdict(list)
        for d in items:
            sp = "train" if d["src_lang"] not in splittable else split_of(d["src_lang"], norm(d["src"]), fval, ftest)
            by_split[sp].append({"id": rid(d["src_lang"], d["tgt_lang"], norm(d["src"]), norm(d["tgt"])),
                                 "src_lang": d["src_lang"], "tgt_lang": d["tgt_lang"], "src": d["src"], "tgt": d["tgt"],
                                 "level": d["level"], "sources": d["sources"]})
            for s in d["sources"]:
                sources[("pairs", pair, s.split(":")[0])] += 1
        files = {}
        for sp, rows in by_split.items():
            rel = f"pairs/{pair}/{sp}-00000-of-00001.parquet"
            write(args.out / rel, rows, schema)
            files[sp] = rel
            summary.append(("pairs", pair, sp, len(rows)))
        configs.append((f"pairs-{pair}", files))

    # ---- lexicon
    schema = pa.schema([("id", pa.string()), ("lang", pa.string()), ("key", pa.string()), ("forms", pa.list_(pa.string())),
                        ("pos", pa.list_(pa.string())), ("fr", pa.list_(pa.string())), ("en", pa.list_(pa.string())),
                        ("pron", pa.list_(pa.string())), ("categories", pa.list_(pa.string())),
                        ("audio", pa.list_(pa.string())), ("sources", pa.list_(pa.string()))])
    groups = defaultdict(list)
    for line in open(args.unified / "lexicon.jsonl", encoding="utf-8"):
        d = json.loads(line)
        groups[d["lang"]].append({"id": rid("lex", d["lang"], d["key"]), **{k: d[k] for k in
                                  ("lang", "key", "forms", "pos", "fr", "en", "pron", "categories", "audio", "sources")}})
        for s in d["sources"]:
            sources[("lexicon", d["lang"], s.split(":")[0])] += 1
    for lang, rows in sorted(groups.items()):
        rel = f"lexicon/{lang}/train-00000-of-00001.parquet"
        write(args.out / rel, rows, schema)
        summary.append(("lexicon", lang, "train", len(rows)))
        configs.append((f"lexicon-{lang}", {"train": rel}))

    # ---- monolingual sentences
    schema = pa.schema([("id", pa.string()), ("lang", pa.string()), ("text", pa.string()), ("sources", pa.list_(pa.string()))])
    groups = defaultdict(lambda: defaultdict(list))
    for line in open(args.unified / "sentences.jsonl", encoding="utf-8"):
        d = json.loads(line)
        sp = split_of(d["lang"], d["key"], fval, ftest) if d["lang"] in splittable else "train"
        groups[d["lang"]][sp].append({"id": rid("sent", d["lang"], d["key"]), "lang": d["lang"], "text": d["text"],
                                      "sources": d["sources"]})
        for s in d["sources"]:
            sources[("sentences", d["lang"], s.split(":")[0])] += 1
    for lang, by_split in sorted(groups.items()):
        files = {}
        for sp, rows in by_split.items():
            rel = f"sentences/{lang}/{sp}-00000-of-00001.parquet"
            write(args.out / rel, rows, schema)
            files[sp] = rel
            summary.append(("sentences", lang, sp, len(rows)))
        configs.append((f"sentences-{lang}", files))

    # ---- stats, scripts, card
    (args.out / "stats").mkdir(parents=True, exist_ok=True)
    with open(args.out / "stats/summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["layer", "config", "split", "rows"])
        w.writerows(summary)
    with open(args.out / "stats/sources.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["layer", "config", "source", "rows"])
        for (layer, cfg, src), n in sorted(sources.items()):
            w.writerow([layer, cfg, src, n])
    (args.out / "scripts").mkdir()
    for p in sorted(args.tools.glob("*.py")) + [args.tools / "README.md"]:
        shutil.copy(p, args.out / "scripts" / p.name)

    total = sum(r[3] for r in summary)
    card = build_card(args.repo_id, configs, summary, sources, total, args.variant)
    (args.out / "README.md").write_text(card, encoding="utf-8")
    print(f"wrote {args.out}: {len(configs)} configs, {total} rows")


SOURCE_NOTES = [
    ("niggli_dictionary(chatgpt_final)", "The Moore–French–English dictionary by Urs Niggli (SIL), parsed and merged into one lexicon"),
    ("niggli_examples", "Example sentences from that dictionary"),
    ("sil_dictionary_dataset", "SIL Moore dictionary entries and examples (Webonary export, Hugging Face copy)"),
    ("dcds_lexicon", "Dictionaries collected from mooreburkina.com apps and PDFs (Mooré, Dioula, Fulfulde, Bambara)"),
    ("dcds_translation", "Translation pairs derived from those dictionaries and bilingual apps/PDFs"),
    ("dcds_speech", "Transcripts of the aligned speech segments (tales, proverbs, riddles, other recordings)"),
    ("dcds_word_recordings", "Single-word Fulfulde recordings"),
    ("mooreburkina_proverbs", "Mooré proverbs with French and English translations, mooreburkina.com"),
    ("mooreburkina_tales", "Mooré–French tales, mooreburkina.com"),
    ("mooreburkina_riddles", "Mooré riddles, mooreburkina.com"),
    ("cier_booklets", "CIER literacy booklets (Du Mooré au Français, Livre de Lecture)"),
    ("peace_corps_lessons", "Peace Corps Burkina Faso, Introduction to the Moore Language (2006)"),
    ("francais_moore_pdf", "A small French–Mooré phrase list"),
    ("udhr", "Universal Declaration of Human Rights"),
    ("dic_v11", "A French–Mooré word list of unrecorded origin"),
]


RELIGIOUS_NOTES = [
    ("jw_nwt", "Mooré–French Bible verse pairs from JW.org (New World Translation); the two sides were scraped side by side and are not aligned by a tool"),
    ("bible_audio_transcripts", "Transcripts of French Bible audio segments (DeliaCorpusDataScript)"),
]


def build_card(repo_id, configs, summary, sources, total, variant="text") -> str:
    religious = variant == "religious"
    size = "10K<n<100K" if total < 100_000 else "100K<n<1M" if total < 1_000_000 else "1M<n<10M"
    y = ["---", ("pretty_name: Delia Religious Text (JW.org and Bible)" if religious else "pretty_name: Delia Corpus (text)"), "license: other", "license_name: non-commercial-research",
         ("language: [fr, mos]" if religious else "language: [fr, en, mos, dyu, ful, bam, gux]"), "multilinguality: [multilingual, translation]",
         "task_categories: [translation, text-generation]", f"size_categories: [{size}]",
         ("tags: [mooré, burkina-faso, low-resource, parallel-corpus, bible]" if religious else "tags: [mooré, dioula, fulfulde, bambara, burkina-faso, low-resource, parallel-corpus, dictionary]"),
         ("extra_gated_heading: Access the Delia Religious Text" if religious else "extra_gated_heading: Access the Delia Corpus (text)"),
         "extra_gated_prompt: >-",
         "  This dataset is shared on request, for research and model development. Each request is reviewed by hand. By requesting access you agree to use it for non-commercial purposes only,",
         "  to credit the original sources listed in the dataset card, and not to redistribute the raw text as a standalone corpus.",
         "extra_gated_fields:", "  Name: text", "  Affiliation: text", "  Intended use: text",
         "  I agree to the terms above and to credit the sources and this dataset: checkbox", "configs:"]
    for name, files in configs:
        y.append(f"- config_name: {name}")
        y.append("  data_files:")
        for sp in ("train", "validation", "test"):
            if sp in files:
                y.append(f"  - split: {sp}")
                y.append(f"    path: {files[sp]}")
    for layer in ("pairs", "lexicon", "sentences"):
        names = [n for n, _ in configs if n.startswith(layer + "-")]
        if not names:
            continue
        y.append(f"- config_name: {layer}-all")
        y.append("  data_files:")
        for sp in ("train", "validation", "test"):
            if layer == "lexicon" and sp != "train":
                continue
            y.append(f"  - split: {sp}")
            y.append(f"    path: {layer}/*/{sp}-*.parquet")
    y.append("---")

    rows = Counter()
    for layer, cfg, sp, n in summary:
        rows[(layer, cfg, sp)] += n
    if religious:
        title = "Delia Religious Text (JW.org and Bible)"
        intro = ("Mooré–French verse pairs from JW.org and sentences from Bible audio transcripts, kept apart from the main "
                 "Delia corpus. Every record lists the source it came from, so one source can be removed without rebuilding the dataset.")
    else:
        title = "Delia Corpus (text)"
        intro = ("Deduplicated text for the languages of Burkina Faso — Mooré, Dioula, Fulfulde, Bambara and Gulmancema — "
                 "with French and English: sentence and word pairs, dictionary entries and monolingual sentences. "
                 "Every record lists the sources it came from, so one source can be removed without rebuilding the corpus.")
    t = ["", f"# {title}", "", intro, "",
         "**Access on request. Research and non-commercial use only.**", "",
         "## Layers", "",
         "| Layer | What it is | Configs |", "|---|---|---|",
         "| `pairs` | Parallel text, local language → French or English. `level` is `word` (short equivalents), `sentence` or `paragraph`. Dictionary definitions are **not** in this layer. | `pairs-<src>-<tgt>`, `pairs-all` |",
         "| `lexicon` | Dictionary entries: forms, part of speech, French and English glosses, pronunciation, categories, audio references. | `lexicon-<lang>` |",
         "| `sentences` | Distinct monolingual sentences (3+ words). | `sentences-<lang>` |", "",
         "Speech (audio with transcripts) is published separately.", "",
         "## Loading", "", "```python", "from datasets import load_dataset",
         f"ds = load_dataset(\"{repo_id}\", \"pairs-mos-fra\")", "print(ds[\"train\"][0])", "```", "",
         "## Rows", "", "| Config | train | validation | test |", "|---|---|---|---|"]
    for name, files in configs:
        layer, cfg = name.split("-", 1)
        t.append(f"| `{name}` | " + " | ".join(str(rows.get((layer, cfg, sp), "—")) for sp in ("train", "validation", "test")) + " |")
    t += ["", "## Splits", "",
          "Splits are decided by a stable hash of the local-language text, so the same sentence is in the same split "
          "in every config and layer (a test sentence cannot reach train through another pair or the sentences layer). "
          "About 3% goes to validation and 3% to test; languages with under 1,000 pairs are train only. Mooré sentences that were in "
          "the earlier frozen validation/test sets keep that role. The dictionary layer is not split.", "",
          "## Sources", "", "| Source | What it is |", "|---|---|"]
    for key, desc in (RELIGIOUS_NOTES if religious else SOURCE_NOTES):
        t.append(f"| `{key}` | {desc} |")
    t += ["", "Row counts per source and config are in `stats/sources.csv`.", "",
          "## Not included", "",
          ("The Bible app pages, the Bible PDF and the audio files (a later batch)." if religious
           else "JW.org and Bible text is published separately as the Delia Religious Text dataset (access on request)."), "",
          "## Notes and limits", "",
          "- Matching is exact after light normalisation (Unicode NFC, lower case, trimmed, surrounding punctuation removed). "
          "Spelling is never rewritten, so attested variants and older orthographies are kept as in the sources.",
          "- The matching key ignores edge hyphens, so a bound suffix such as `-a` and the word `a` share one lexicon entry; "
          "their original forms and parts of speech are both listed.",
          "- Dictionary-derived pairs are short and repetitive; use the `level` and `sources` columns to choose what to train on.",
          "- Several sources are re-parsings of the same dictionary, so source counts overlap by design.", "",
          "## Built with", "", "The scripts in `scripts/` rebuild this folder from the original sources "
          "(`inventory.py` → `build_index.py` → `build_unified.py` → `export_hf.py`).", ""]
    return "\n".join(y + t)


if __name__ == "__main__":
    main()
