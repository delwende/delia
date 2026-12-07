"""Build one index of the unique corpus from an inventory (see inventory.py).

Reads files.csv and writes index.csv with ONE row per unique file content, saying
which copy is the canonical one, where every other copy is, what kind of thing it
is, and whether it is kept or left out (and why). Nothing on disk is moved,
changed or deleted.

Left out of the corpus:
  reference-code   MooreSpeechCorpora-main (someone else's toolkit; we use none of it)
  jw               JW.org material and everything derived from it
  bible            Bible texts and recordings
  archive-extracted a zip whose contents already exist unpacked
Files that merely repeat another file are not "excluded": they appear once as the
canonical row, with the copies listed.
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

AUDIO = {"mp3", "m4a", "wav", "webm", "ogg", "flac", "aac"}
DOCS = {"pdf", "docx", "doc", "pptx", "xlsx", "xls", "odt"}
TABLES = {"csv", "tsv", "jsonl", "json", "parquet", "ndjson", "plk"}
TEXT = {"txt", "md", "srt", "rttm"}
WEB = {"html", "htm"}
CODE = {"py", "js", "sh", "ipynb", "yml", "yaml", "toml", "cfg", "lock", "css", "map"}
IMAGES = {"png", "jpg", "jpeg", "gif", "svg", "webp"}

DCDS = "sources/deliacorpusdatascript/"

JW = re.compile(r"(^|[/_ .-])jw[_.-]|rights_permission_required|dataset-to-be-analyse/data/mos_fr/|"
                r"dataset-to-be-analyse/data/data\.tsv$")
BIBLE = re.compile(r"bibl|bibeln|/osa/|testament|evangile|scripture|gospel")

# Lower number = preferred as the canonical copy.
PREFERENCE = [
    "dataset-to-be-analyse/", "chatgpt/", "fulfulde-speech/", "dataset-to-be-analyse", "soins-de-sante/",
    "geographie/", "language/dataset/", DCDS, "language/moore-corpus-toolkit/",
]


def category(ext: str) -> str:
    for name, group in (("audio", AUDIO), ("document", DOCS), ("table", TABLES), ("text", TEXT),
                        ("web_page", WEB), ("code", CODE), ("image", IMAGES)):
        if ext in group:
            return name
    return {"zip": "archive", "sqlite": "database"}.get(ext, "other")


def layer(root: str, p: str) -> str:
    """raw = collected source material; derived = produced by a pipeline or by ChatGPT; meta = tools and notes."""
    if root != "corpus":
        return "derived"
    if p.startswith(DCDS):
        sub = p[len(DCDS):]
        if sub.startswith(("data/raw", "data/apps")):
            return "raw"
        if sub.startswith("corpus/"):
            return "derived"
        return "meta"
    if p.startswith(("chatgpt/", "dataset-to-be-analyse/moore-data-sentences/", "dataset-to-be-analyse/data/mos_fr/",
                     "unified/")):
        return "derived"
    if p.startswith("language/moore-corpus-toolkit/"):
        return "meta"
    return "raw"


def exclusion(root: str, p: str, scripture_apps: set[str] = frozenset()) -> str | None:
    if root == "corpus" and p.startswith("language/moorespeechcorpora-main/"):
        return "reference-code"
    if JW.search(p):
        return "jw"
    if BIBLE.search(p):
        return "bible"
    m = re.match(re.escape(DCDS) + r"data/apps/apps/([0-9a-f]+)/", p)
    if m and m.group(1) in scripture_apps:
        return "bible"
    return None


MIXED = re.compile(re.escape(DCDS) + r"corpus/text/[^/]+\.txt$")


def note(p: str) -> str:
    if MIXED.search(p):
        return "mixed: contains scripture lines, filter at unit level"
    return ""


def rank(root: str, p: str) -> tuple[int, str]:
    if root != "corpus":
        return (99, p)
    for i, prefix in enumerate(PREFERENCE):
        if p.startswith(prefix):
            return (i, p)
    return (50, p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inventory", type=Path, required=True, help="folder with files.csv and summary.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dcds-manifest", type=Path, help="DeliaCorpusDataScript data/apps/app_manifest.csv, to find "
                    "scripture apps stored under neutral folder names")
    args = ap.parse_args()
    scripture_apps = set()
    if args.dcds_manifest:
        for m in csv.DictReader(open(args.dcds_manifest, encoding="utf-8-sig")):
            if "/osa/" in m["app_url"] or m["collection"] == "religious" or "fcbh" in m["app_url"]:
                scripture_apps.add(m["app_id"].lower())

    rows = list(csv.DictReader(open(args.inventory / "files.csv", encoding="utf-8")))
    summary = json.load(open(args.inventory / "summary.json", encoding="utf-8"))
    fully_extracted = {z["zip"] for z in summary["zips"]
                       if z.get("members") and z["members_already_on_disk"] >= z["members"]}

    groups = defaultdict(list)
    for r in rows:
        r["lp"] = r["path"].lower()
        groups[r["sha256"]].append(r)

    out_rows = []
    for sha, g in groups.items():
        g.sort(key=lambda r: rank(r["root"], r["lp"]))
        head = g[0]
        reasons = {e for r in g if (e := exclusion(r["root"], r["lp"], scripture_apps))}
        status, why = "keep", ""
        if reasons:
            status, why = "excluded", sorted(reasons, key=["reference-code", "jw", "bible"].index)[0]
        elif head["ext"] == "zip" and f"{head['root']}:{head['path']}" in fully_extracted:
            status, why = "excluded", "archive-extracted"
        elif int(head["size"]) == 0:
            status, why = "excluded", "empty"
        out_rows.append({
            "sha256": sha, "size": head["size"], "ext": head["ext"], "category": category(head["ext"]),
            "layer": layer(head["root"], head["lp"]), "status": status, "reason": why,
            "canonical": f"{head['root']}:{head['path']}", "copies": len(g),
            "other_locations": " | ".join(f"{r['root']}:{r['path']}" for r in g[1:]),
            "note": note(head["lp"]),
        })

    args.out.mkdir(parents=True, exist_ok=True)
    out_rows.sort(key=lambda r: (r["status"], r["category"], r["canonical"]))
    with open(args.out / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    def total(sel):
        return sum(int(r["size"]) for r in sel)
    keep = [r for r in out_rows if r["status"] == "keep"]
    stats = {
        "unique_contents": len(out_rows), "unique_bytes": total(out_rows),
        "kept": {"files": len(keep), "bytes": total(keep)},
        "excluded": {k: {"files": sum(1 for r in out_rows if r["reason"] == k),
                         "bytes": total([r for r in out_rows if r["reason"] == k])}
                     for k in sorted({r["reason"] for r in out_rows if r["status"] == "excluded"})},
        "kept_by_category": {c: {"files": n, "bytes": b} for c, (n, b) in sorted(
            ((c, (sum(1 for r in keep if r["category"] == c), total([r for r in keep if r["category"] == c])))
             for c in {r["category"] for r in keep}), key=lambda kv: -kv[1][1])},
        "kept_by_layer": dict(Counter(r["layer"] for r in keep)),
    }
    (args.out / "index_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
