"""Publish a prepared folder (dataset or model) to the Hugging Face organisation, access on request.

Dry run by default: it lists what would be uploaded and changes nothing. Add --yes to really upload.
The token is read from the HF_TOKEN environment variable, never from the command line.

    export HF_TOKEN=...            # a write token for the organisation
    python publish.py ../corpus/unified/hf/delia-corpus-text --repo-id aikinggroup/delia-corpus-text --type dataset
    python publish.py ... --yes                      # uploads; the repository stays PRIVATE
    python publish.py ... --yes --public             # also makes it visible; access stays on request

Order of operations with --yes: create the repository (private) -> upload the folder -> set access to
"manual" (every request is approved by hand) -> only then, with --public, make it visible.
So the data is never visible without the access gate.
"""
import argparse
import os
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--repo-id", required=True, help="for example aikinggroup/delia-corpus-text")
    ap.add_argument("--type", choices=["dataset", "model"], required=True)
    ap.add_argument("--public", action="store_true", help="make the repository visible (default: stays private)")
    ap.add_argument("--yes", action="store_true", help="really upload (default: dry run)")
    args = ap.parse_args()

    files = [p for p in args.folder.rglob("*") if p.is_file()]
    size = sum(p.stat().st_size for p in files)
    print(f"{args.type} {args.repo_id}: {len(files)} files, {size / 1e6:.1f} MB from {args.folder}")
    if not (args.folder / "README.md").exists():
        sys.exit("no README.md in the folder: the dataset/model card is required")
    if not args.yes:
        print("dry run: nothing uploaded. Add --yes to upload" + (" and --public to make it visible." if not args.public else "."))
        return

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("set HF_TOKEN (a write token) in your shell first")
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(args.repo_id, repo_type=args.type, private=True, exist_ok=True)
    api.upload_folder(folder_path=str(args.folder), repo_id=args.repo_id, repo_type=args.type,
                      commit_message="Add " + args.repo_id.split("/")[-1])
    api.update_repo_settings(args.repo_id, repo_type=args.type, gated="manual")
    print("uploaded, access set to manual approval")
    if args.public:
        api.update_repo_settings(args.repo_id, repo_type=args.type, private=False)
        print(f"now visible: https://huggingface.co/{'datasets/' if args.type == 'dataset' else ''}{args.repo_id}")
    else:
        print("still private. Review it on Hugging Face, then run again with --public to make it visible.")


if __name__ == "__main__":
    main()
