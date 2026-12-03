"""Download the enabled datasets from configs/data.yaml into data/raw/.

Usage:
    python scripts/download_data.py                 # all enabled sources
    python scripts/download_data.py --config configs/data.yaml

* Sources of type `hf_parquet` download from the Hugging Face Hub (no account needed).
* Sources of type `voc` are local folders: this script only checks they exist and prints
  how to fetch them (Kaggle / manual download), because they need a login or manual steps.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from helmetwatch.data_prep import load_config  # noqa: E402

VOC_HINTS = {
    "andrewmvd": "kaggle datasets download -d andrewmvd/hard-hat-detection -p data/raw/andrewmvd --unzip",
    "shwd": "Download VOC2028 from the SHWD GitHub page (see data/README.md) and unzip to data/raw/shwd",
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "data.yaml"))
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    ok = True
    for name, src in cfg["sources"].items():
        if not src.get("enabled"):
            print(f"[skip] {name} (disabled in config)")
            continue
        if src["type"] == "hf_parquet":
            from huggingface_hub import hf_hub_download

            dest = Path(args.raw_dir) / name
            for f in src["files"]:
                p = hf_hub_download(src["repo"], f, repo_type="dataset", local_dir=dest)
                print(f"[ok]   {name}: {p}")
        elif src["type"] == "voc":
            path = ROOT / src["path"]
            if path.exists() and any(path.rglob("*.xml")):
                print(f"[ok]   {name}: found VOC files in {path}")
            else:
                ok = False
                print(f"[todo] {name}: no VOC files in {path}. Fetch with:\n       {VOC_HINTS.get(name, '(see data/README.md)')}")
        else:
            raise ValueError(f"unknown source type {src['type']!r} for {name}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
