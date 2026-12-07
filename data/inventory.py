"""Fingerprint every file in the corpus locations and find exact duplicates.

Read-only: nothing is moved, changed or deleted. Writes three files to --out:
  files.csv       one row per file: root, relative path, size, extension, sha256, crc32
  duplicates.csv  one row per set of identical files (same sha256): count, size, wasted bytes, all paths
  summary.json    totals per root and per extension, duplicate totals, zips already extracted elsewhere

Zip files are not opened for hashing; their members are compared by (size, CRC32)
against the files found on disk, so a zip whose contents already exist unpacked
is reported as such.
"""
import argparse
import csv
import hashlib
import json
import os
import zipfile
import zlib
from collections import defaultdict
from pathlib import Path

SKIP_DIRS = {"unified", ".git", "node_modules", "venv", ".venv", "__pycache__", ".ipynb_checkpoints", ".idea", ".cache"}
SKIP_FILES = {".DS_Store"}


def is_junk(name: str) -> bool:
    """macOS metadata that zip tools add: __MACOSX/ folders, ._ files, .DS_Store."""
    base = name.rsplit("/", 1)[-1]
    return name.startswith("__MACOSX/") or base.startswith("._") or base == ".DS_Store"


def fingerprint(path: Path) -> tuple[str, int]:
    sha, crc = hashlib.sha256(), 0
    with path.open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            sha.update(chunk)
            crc = zlib.crc32(chunk, crc)
    return sha.hexdigest(), crc & 0xFFFFFFFF


def walk(name: str, root: Path):
    if root.is_file():  # a single loose file given as a root
        yield name, root.parent, root
        return
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            if fn in SKIP_FILES:
                continue
            p = Path(dirpath) / fn
            if p.is_symlink() or not p.is_file():
                continue
            yield name, root, p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", action="append", required=True, metavar="NAME=PATH",
                    help="a location to scan, e.g. corpus=/path/to/corpus (repeatable)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for spec in args.root:
        name, _, path = spec.partition("=")
        for n, root, p in walk(name, Path(path)):
            sha, crc = fingerprint(p)
            rows.append({"root": n, "path": str(p.relative_to(root)), "size": p.stat().st_size,
                         "ext": p.suffix.lower().lstrip("."), "sha256": sha, "crc32": f"{crc:08x}"})
        print(f"scanned {name}: {sum(1 for r in rows if r['root'] == name)} files")

    with open(args.out / "files.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["root", "path", "size", "ext", "sha256", "crc32"])
        w.writeheader()
        w.writerows(rows)

    groups = defaultdict(list)
    for r in rows:
        groups[r["sha256"]].append(r)
    dups = [g for g in groups.values() if len(g) > 1 and g[0]["size"] > 0]
    dups.sort(key=lambda g: -(g[0]["size"] * (len(g) - 1)))
    with open(args.out / "duplicates.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sha256", "copies", "size", "wasted_bytes", "ext", "locations"])
        for g in dups:
            w.writerow([g[0]["sha256"], len(g), g[0]["size"], g[0]["size"] * (len(g) - 1), g[0]["ext"],
                        " | ".join(f"{r['root']}:{r['path']}" for r in g)])

    on_disk = {(r["size"], r["crc32"]) for r in rows if not r["path"].lower().endswith(".zip")}
    zips = []
    for r in rows:
        if not r["path"].lower().endswith(".zip"):
            continue
        base = next(Path(s.partition("=")[2]) for s in args.root if s.partition("=")[0] == r["root"])
        base = base.parent if base.is_file() else base
        try:
            with zipfile.ZipFile(base / r["path"]) as z:
                members = [i for i in z.infolist() if not i.is_dir() and not is_junk(i.filename)]
                found = sum(1 for i in members if (i.file_size, f"{i.CRC:08x}") in on_disk)
                zips.append({"zip": f"{r['root']}:{r['path']}", "size": r["size"], "members": len(members),
                             "members_already_on_disk": found})
        except zipfile.BadZipFile:
            zips.append({"zip": f"{r['root']}:{r['path']}", "size": r["size"], "error": "not a readable zip"})

    per_root, per_ext = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for r in rows:
        per_root[r["root"]][0] += 1
        per_root[r["root"]][1] += r["size"]
        per_ext[r["ext"] or "(none)"][0] += 1
        per_ext[r["ext"] or "(none)"][1] += r["size"]
    summary = {
        "files": len(rows), "bytes": sum(r["size"] for r in rows),
        "unique_files": len(groups), "unique_bytes": sum(g[0]["size"] for g in groups.values()),
        "duplicate_sets": len(dups), "wasted_bytes": sum(g[0]["size"] * (len(g) - 1) for g in dups),
        "per_root": {k: {"files": v[0], "bytes": v[1]} for k, v in per_root.items()},
        "per_extension": {k: {"files": v[0], "bytes": v[1]} for k, v in sorted(per_ext.items(), key=lambda kv: -kv[1][1])[:25]},
        "zips": zips,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("per_extension", "zips")}, indent=2))


if __name__ == "__main__":
    main()
