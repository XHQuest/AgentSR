"""Download selected Hugging Face dataset files into isolated local directories."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["reviews", "esci", "shoppingbench"])
    parser.add_argument("--repo-id", help="Hugging Face dataset repository")
    parser.add_argument("--pattern", action="append", required=True, help="file glob, repeatable")
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    repo = args.repo_id or {"reviews": "McAuley-Lab/Amazon-Reviews-2023"}.get(args.dataset)
    if not repo:
        parser.error("provide --repo-id for the licensed dataset mirror")
    external = args.dataset == "shoppingbench"
    target = (args.output_dir / ("eval_external" if external else args.dataset)).resolve()
    if ("eval_external" in target.parts) != external:
        parser.error("invalid dataset destination")
    from huggingface_hub import snapshot_download
    print(snapshot_download(repo_id=repo, repo_type="dataset", local_dir=target,
                            allow_patterns=args.pattern))


if __name__ == "__main__":
    main()
