"""Download the primary dataset from the Hugging Face Hub into data/raw/.

Phase 1A. Acquisition only — this script does not clean, modify or split anything.

The dataset is a *derived* corpus whose upstream licensing has not been fully
verified (see docs/DATASET_SELECTION.md section 15). The --accept-license flag
is required so that acquisition is a deliberate act by someone who has read the
dataset page, not an incidental side effect of running a script.

Usage:
    python src/download_dataset.py --accept-license
    python src/download_dataset.py --accept-license --revision <sha>

Writes data/raw/ACQUISITION.json recording exactly what was fetched, from which
revision, when, and with what file hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ID = "ourafla/Mental-Health_Text-Classification_Dataset"
REPO_TYPE = "dataset"

# Filenames exactly as published. Note the provider's spelling of
# "mental_heath_unbanlanced" - both "health" and "unbalanced" are misspelled
# in the real filename. Do not "correct" these.
FILES = [
    "mental_heath_unbanlanced.csv",
    "mental_health_combined_test.csv",
    "mental_health_feature_engineered.csv",
]

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

LICENSE_NOTICE = """
Dataset:  Mental Health Text Classification Dataset (4-Class)
Source:   https://huggingface.co/datasets/ourafla/Mental-Health_Text-Classification_Dataset
License:  cc-by-4.0 as tagged on the repository

This is a DERIVED dataset built from three upstream corpora. Whether those
upstream licences permit this redistribution has NOT been verified by this
project. See docs/DATASET_SELECTION.md section 15.

The provider states the dataset is for research and education only, and that it
is not a clinical tool and must not be used for diagnosis, triage or crisis
intervention.

Downloaded files are gitignored and are never committed to this repository.

Re-run with --accept-license to confirm you have read the dataset page.
"""


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    """Return the SHA-256 hex digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--accept-license",
        action="store_true",
        help="Confirm you have read the dataset page and its licence terms.",
    )
    parser.add_argument(
        "--revision",
        default="main",
        help="Branch, tag or commit SHA to pin. Default: main.",
    )
    args = parser.parse_args(argv)

    if not args.accept_license:
        print(LICENSE_NOTICE)
        return 1

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print(
            "huggingface_hub is not installed.\n"
            "    pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    record: dict = {
        "repo_id": REPO_ID,
        "repo_type": REPO_TYPE,
        "requested_revision": args.revision,
        "acquired_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "license_as_tagged": "cc-by-4.0",
        "files": [],
    }

    for filename in FILES:
        print(f"fetching {filename} ...", flush=True)
        try:
            cached = hf_hub_download(
                repo_id=REPO_ID,
                repo_type=REPO_TYPE,
                filename=filename,
                revision=args.revision,
                local_dir=str(RAW_DIR),
            )
        except Exception as exc:  # network, auth, missing file
            print(f"  FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
            record["files"].append({"filename": filename, "status": "failed",
                                    "error": f"{type(exc).__name__}: {exc}"})
            continue

        path = Path(cached)
        size = path.stat().st_size
        digest = sha256_of(path)
        record["files"].append({
            "filename": filename,
            "status": "ok",
            "path": str(path.relative_to(RAW_DIR.parents[1])),
            "size_bytes": size,
            "sha256": digest,
        })
        print(f"  ok  {size:,} bytes  sha256={digest[:16]}...")

    # Resolve the actual commit the files came from, so the record pins a SHA
    # rather than a moving branch name.
    try:
        from huggingface_hub import HfApi

        info = HfApi().dataset_info(REPO_ID, revision=args.revision)
        record["resolved_revision"] = info.sha
    except Exception as exc:
        record["resolved_revision"] = None
        record["resolved_revision_error"] = f"{type(exc).__name__}: {exc}"

    out = RAW_DIR / "ACQUISITION.json"
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"\nacquisition record written to {out}")

    failed = [f for f in record["files"] if f["status"] != "ok"]
    if failed:
        print(f"{len(failed)} file(s) failed to download.", file=sys.stderr)
        return 1

    print("\nNext: python src/data_loader.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
