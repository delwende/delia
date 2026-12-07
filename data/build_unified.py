"""Build the unified (deduplicated) corpus tables from the original parsed sources.

Inputs are the primary tables (not the derived MT_READY / finetune data, which are built
from them): ChatGPT's dictionary bundles, the DeliaCorpusDataScript output, and our own
mooreburkina and SIL extractions. Each distinct unit appears ONCE and lists every source
that contained it. Nothing in the originals is changed.

Outputs (in --out):
  lexicon.jsonl         one record per (language, normalised headword): forms, pos, French/English glosses, pronunciation, sources
  pairs.jsonl           one record per distinct (source text, target text): level word | sentence | paragraph, sources
  sentences.jsonl       one record per distinct monolingual sentence, with the sources it came from
  speech_segments.csv   audio segments with their transcript (DeliaCorpusDataScript), deduplicated
  speech_words.csv      single-word recordings
  build_report.json     counts per source, how many units were merged, rows left out

Matching is exact after light normalisation (Unicode NFC, lower case, trimmed, surrounding
punctuation and extra spaces removed). Spelling is NEVER rewritten, so the Mooré letters
and attested variants stay as they are in the sources.

Left out: JW.org material, Bible/scripture rows (found by the app manifest and by file name).
"""
import argparse
import csv
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

csv.field_size_limit(sys.maxsize)
BIBLE = re.compile(r"/osa/|fcbh|bibl|bibeln|evangile|gospel|testament|scripture", re.I)


def norm(s) -> str:
    s = unicodedata.normalize("NFC", str(s)).lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .,;:!?«»\"'’“”()[]-–—*…")


def nwords(s: str) -> int:
    return len(s.split())


def level(a: str, b: str = "") -> str:
    """word = short equivalents; sentence/paragraph = real running text on BOTH sides;
    gloss = a headword with a long definition (belongs to the lexicon, never to pairs)."""
    na, nb = nwords(a), nwords(b)
    if max(na, nb) > 40:
        return "paragraph"
    if na >= 3 and nb >= 3:
        return "sentence"
    if na <= 2 and nb <= 3:
        return "word"
    return "gloss"


def rows(path: Path, delim=",", skip_comments=False):
    with open(path, encoding="utf-8-sig", newline="") as f:
        lines = (ln for ln in f if not (skip_comments and ln.startswith("#")))
        yield from csv.DictReader(lines, delimiter=delim)


class Tables:
    def __init__(self, scripture_apps: set[str]):
        self.scripture_apps = scripture_apps
        self.lex = {}          # (lang, key) -> record
        self.pairs = {}        # (src_lang, tgt_lang, src_key, tgt_key) -> record
        self.sent = {}         # (lang, key) -> record
        self.seen = Counter()  # rows read per source
        self.left_out = Counter()

    def is_scripture(self, *texts) -> bool:
        for t in texts:
            if not t:
                continue
            if BIBLE.search(t):
                return True
            m = re.search(r"apps/([0-9a-f]{16})/", t)
            if m and m.group(1) in self.scripture_apps:
                return True
        return False

    def add_lex(self, lang, head, source, pos="", fr=(), en=(), pron="", cat="", audio=""):
        key = norm(head)
        if not key:
            return
        self.seen[f"lexicon:{source}"] += 1
        r = self.lex.setdefault((lang, key), {"lang": lang, "key": key, "forms": [], "pos": [], "fr": [], "en": [],
                                              "pron": [], "categories": [], "audio": [], "sources": []})
        for field, vals in (("forms", [head.strip()]), ("pos", [pos]), ("fr", fr), ("en", en),
                            ("pron", [pron]), ("categories", [cat]), ("audio", [audio]), ("sources", [source])):
            for v in vals:
                v = (v or "").strip()
                if v and v not in r[field]:
                    r[field].append(v)

    def add_pair(self, sl, tl, s, t, source, lvl=None):
        sk, tk = norm(s), norm(t)
        if not sk or not tk:
            return
        lv = lvl or level(sk, tk)
        if lv == "gloss":
            self.left_out["gloss_pairs(definitions stay in the lexicon)"] += 1
            return
        self.seen[f"pairs:{source}"] += 1
        r = self.pairs.setdefault((sl, tl, sk, tk), {"src_lang": sl, "tgt_lang": tl, "src": s.strip(), "tgt": t.strip(),
                                                    "level": lv, "sources": []})
        if source not in r["sources"]:
            r["sources"].append(source)

    def add_sentence(self, lang, text, source):
        key = norm(text)
        if not key or nwords(key) < 3:
            return
        self.seen[f"sentences:{source}"] += 1
        r = self.sent.setdefault((lang, key), {"lang": lang, "text": text.strip(), "key": key, "sources": []})
        if source not in r["sources"]:
            r["sources"].append(source)


def load_moore_chatgpt(t: Tables, bundles: Path):
    # Lexicon: the final database (earlier bundles are older versions of the same entries).
    for r in rows(bundles / "moore_final_database_bundle/02_lexicon_master_final.csv"):
        fr, en = [], []
        try:
            for s in json.loads(r["senses_json"] or "[]"):
                fr += s.get("definition_fr", [])
                en += s.get("definition_en", [])
        except json.JSONDecodeError:
            pass
        src = "niggli_dictionary(chatgpt_final)"
        t.add_lex("mos", r["lemma"], src, r["part_of_speech"], fr, en, r["pronunciation"], r["categories"])
        if r["dictionary_headword"] and norm(r["dictionary_headword"]) != norm(r["lemma"]):
            t.add_lex("mos", r["dictionary_headword"], src, r["part_of_speech"], fr, en, r["pronunciation"], r["categories"])
    # Example sentences from the dictionary
    for r in rows(bundles / "moore_dictionary_dataset_bundle/03_moore_parallel_sentences.csv"):
        t.add_pair("mos", "fra", r["moore"], r["french"], "niggli_examples", "sentence")
        t.add_pair("mos", "eng", r["moore"], r["english"], "niggli_examples", "sentence")
        t.add_sentence("mos", r["moore"], "niggli_examples")
    v2 = bundles / "moore_final_fusion_v2_bundle"
    for r in rows(v2 / "03_cier_fr_moore_parallel_high_confidence.csv"):
        t.add_pair("mos", "fra", r["moore"], r["french"], "cier_booklets")
        t.add_sentence("mos", r["moore"], "cier_booklets")
    for r in rows(v2 / "04_cier_fr_moore_lexical_pairs.csv"):
        t.add_pair("mos", "fra", r["moore"], r["french"], "cier_booklets", "word")
    for r in rows(v2 / "05_cier_moore_monolingual_sentences.csv"):
        t.add_sentence("mos", r["moore"], "cier_booklets")
    for r in rows(v2 / "06_peacecorps_en_moore_pairs.csv"):
        t.add_pair("mos", "eng", r["moore"], r["english"], "peace_corps_lessons")
    for r in rows(bundles / "fr_moore_enrichment_bundle/fr_moore_parallel_phrases.csv"):
        t.add_pair("mos", "fra", r["moore_source"], r["french_source"], "francais_moore_pdf")


def load_ours(t: Tables, data: Path):
    for r in rows(data / "moore-data/proverbes/all_proverbes_pairs.tsv", "\t"):
        for src_f, fr_f, en_f in (("moore", "french", "english"), ("moore_meaning", "french_meaning", "english_meaning")):
            if r.get(src_f):
                t.add_sentence("mos", r[src_f], "mooreburkina_proverbs")
                if r.get(fr_f):
                    t.add_pair("mos", "fra", r[src_f], r[fr_f], "mooreburkina_proverbs", "sentence")
                if r.get(en_f):
                    t.add_pair("mos", "eng", r[src_f], r[en_f], "mooreburkina_proverbs", "sentence")
    # SIL dictionary dataset (Hugging Face copy): word-level and sentence-level rows
    for r in rows(data / "mos_en_dataset/mos_en_fr.tsv", "\t"):
        m = r["moore"]
        fr = r["french"] if r["french"] not in ("", "-") else ""
        if nwords(m) >= 3:
            if fr:
                t.add_pair("mos", "fra", m, fr, "sil_dictionary_dataset", "sentence")
            if r["english"]:
                t.add_pair("mos", "eng", m, r["english"], "sil_dictionary_dataset", "sentence")
            t.add_sentence("mos", m, "sil_dictionary_dataset")
        else:
            t.add_lex("mos", m, "sil_dictionary_dataset", fr=[fr] if fr else [], en=[r["english"]],
                      audio=r["audio_url"] if r["audio_url"] not in ("", "-") else "")
    for r in rows(data / "data/dic_v11.tsv", "\t"):
        t.add_lex("mos", r["mos"], "dic_v11", fr=[r["fr"]])
        t.add_pair("mos", "fra", r["mos"], r["fr"], "dic_v11", "word")
    for r in rows(data / "data/dh_v1.tsv", "\t"):
        t.add_pair("mos", "fra", r["mos"], r["fr"], "udhr")
        t.add_sentence("mos", r["mos"], "udhr")


def load_dcds(t: Tables, dcds: Path):
    for lang in ("mos", "dyu", "ful", "bam"):
        for r in rows(dcds / f"lexicon/{lang}.csv"):
            if t.is_scripture(r.get("app_url", "")):
                t.left_out["bible:lexicon"] += 1
                continue
            t.add_lex(lang, r["headword"], "dcds_lexicon", r["part_of_speech"], [r["fr"]], [r["en"]], r["phonetic"], r["category"])
    for path in sorted((dcds / "translation").glob("*.csv")):
        sl, tl = path.stem.split("-")
        tl = {"fr": "fra", "en": "eng"}[tl]
        for r in rows(path):
            if t.is_scripture(r.get("source_file", "")):
                t.left_out["bible:translation"] += 1
                continue
            t.add_pair(sl, tl, r["source"], r["target"], f"dcds_translation:{r['origin']}")
            if nwords(r["source"]) >= 3:
                t.add_sentence(sl, r["source"], f"dcds_translation:{r['origin']}")
    for path in sorted((dcds / "parallel_stories").glob("*.jsonl")):
        sl = path.stem.split("-")[0]
        for line in open(path, encoding="utf-8"):
            d = json.loads(line)
            for a, b in zip(d["local_paragraphs"], d["fr_paragraphs"]):
                t.add_pair(sl, "fra", a, b, "mooreburkina_tales", "paragraph" if nwords(a) > 40 else "sentence")
    for line in open(dcds / "riddles/mos.jsonl", encoding="utf-8"):
        d = json.loads(line)
        for k in ("riddle", "answer"):
            t.add_sentence("mos", d[k], "mooreburkina_riddles")


def speech(dcds: Path, t: Tables, out: Path, report: dict):
    seg_rows, seen = [], set()
    per = Counter()
    for lang in ("mos", "dyu", "ful", "gux", "fr", "en"):
        p = dcds / f"speech/{lang}/segments.csv"
        if not p.exists():
            continue
        for r in rows(p):
            if t.is_scripture(r.get("source_file", ""), r.get("app_url", ""), r.get("title", "")):
                t.left_out["bible:speech_segments"] += 1
                continue
            key = (lang, r["audio"], r["start"], r["end"])
            if key in seen:
                per["duplicate"] += 1
                continue
            seen.add(key)
            path = f"sources/DeliaCorpusDataScript/corpus/speech/{lang}/{r['audio']}"
            seg_rows.append({"lang": lang, "audio": path, "start": r["start"], "end": r["end"], "duration": r["duration"],
                             "text": r["text"], "collection": r["collection"], "title": r["title"]})
            per[lang] += 1
            if lang in ("mos", "dyu", "ful", "gux"):
                t.add_sentence(lang, r["text"], "dcds_speech")
    with open(out / "speech_segments.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["lang", "audio", "start", "end", "duration", "text", "collection", "title"])
        w.writeheader()
        w.writerows(seg_rows)
    word_rows = []
    for r in rows(dcds / "speech/ful/words.csv"):
        word_rows.append({"lang": "ful", "audio": f"sources/DeliaCorpusDataScript/corpus/speech/ful/{r['audio']}",
                          "text": r["text"], "fr": r["fr"], "en": r["en"]})
        t.add_lex("ful", r["text"], "dcds_word_recordings", fr=[r["fr"]], en=[r["en"]], audio=r["audio"])
    with open(out / "speech_words.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["lang", "audio", "text", "fr", "en"])
        w.writeheader()
        w.writerows(word_rows)
    report["speech_segments"] = dict(per)
    report["speech_words"] = len(word_rows)
    missing = sum(1 for r in seg_rows if not Path(r["audio"]).exists())
    report["speech_segments_audio_file_missing"] = missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True, help="the corpus folder (parent of dataset-to-be-analyse, sources, unified)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    c = args.corpus
    dcds = c / "sources/DeliaCorpusDataScript"
    scripture = set()
    for m in rows(dcds / "data/apps/app_manifest.csv"):
        if "/osa/" in m["app_url"] or m["collection"] == "religious" or "fcbh" in m["app_url"]:
            scripture.add(m["app_id"].lower())

    t = Tables(scripture)
    load_moore_chatgpt(t, c / "unified/unpacked")
    load_ours(t, c / "dataset-to-be-analyse")
    load_dcds(t, dcds / "corpus")
    args.out.mkdir(parents=True, exist_ok=True)
    report = {}
    speech(dcds / "corpus", t, args.out, report)
    # speech(): needs corpus-relative audio paths to exist; resolved from the corpus folder
    for name, table in (("lexicon", t.lex), ("pairs", t.pairs), ("sentences", t.sent)):
        with open(args.out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for rec in table.values():
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    report["units"] = {"lexicon": len(t.lex), "pairs": len(t.pairs), "sentences": len(t.sent)}
    report["rows_read_per_source"] = dict(sorted(t.seen.items()))
    report["rows_read_total"] = sum(t.seen.values())
    report["left_out"] = dict(t.left_out)
    by = defaultdict(Counter)
    for (lang, _), r in t.lex.items():
        by["lexicon"][lang] += 1
    for (sl, tl, _, _), r in t.pairs.items():
        by["pairs"][f"{sl}->{tl} {r['level']}"] += 1
    for (lang, _), r in t.sent.items():
        by["sentences"][lang] += 1
    report["by_language"] = {k: dict(v) for k, v in by.items()}
    report["merged_from_multiple_sources"] = {
        "lexicon": sum(1 for r in t.lex.values() if len(r["sources"]) > 1),
        "pairs": sum(1 for r in t.pairs.values() if len(r["sources"]) > 1),
        "sentences": sum(1 for r in t.sent.values() if len(r["sources"]) > 1)}
    (args.out / "build_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
