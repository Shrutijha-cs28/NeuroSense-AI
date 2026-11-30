"""Fetch the Alzheimer and control EEG recordings from NEMAR on004504.

Downloads only the denoised EEGLAB files and the dataset metadata. All files
are placed under data/raw/, which is excluded from Git.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = "https://data.nemar.org/on004504/v1.0.0"
OUTPUT = ROOT / "data" / "raw" / "nemar_on004504"


def download(url: str, destination: Path, expected_size: int | None = None) -> None:
    if destination.is_file() and (expected_size is None or destination.stat().st_size == expected_size):
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "NeuroSenseAI research prototype"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
    except (OSError, urllib.error.URLError):
        temporary.unlink(missing_ok=True)
        raise
    actual_size = temporary.stat().st_size
    if expected_size is not None and actual_size != expected_size:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Size check failed for {destination.name}: {actual_size} != {expected_size}")
    temporary.replace(destination)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-ftd", action="store_true",
                        help="also download FTD participants; the trainer defaults to AD vs control")
    parser.add_argument("--max-participants", type=int,
                        help="download only the first N eligible participants (useful for a smoke run)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest_url = f"{DATASET_ROOT}/manifest.json"
    with urllib.request.urlopen(manifest_url, timeout=60) as response:
        manifest = json.load(response)
    by_path = {entry["path"]: entry for entry in manifest}

    for filename in ("participants.tsv", "dataset_description.json", "README.md"):
        entry = by_path[filename]
        download(entry["url"], OUTPUT / filename, entry["size"])

    with (OUTPUT / "participants.tsv").open(encoding="utf-8", newline="") as source:
        participants = list(csv.DictReader(source, delimiter="\t"))
    allowed_groups = {"A", "C", "F"} if args.include_ftd else {"A", "C"}
    selected = [row for row in participants if row["Group"].strip() in allowed_groups]
    if args.max_participants:
        if args.max_participants < 2:
            raise SystemExit("--max-participants must be at least 2.")
        selected = []
        groups = sorted(allowed_groups)
        per_group = max(1, args.max_participants // len(groups))
        for group in groups:
            selected.extend([row for row in participants if row["Group"].strip() == group][:per_group])
        selected = selected[:args.max_participants]

    downloads = []
    for row in selected:
        participant = row["participant_id"].strip()
        rel = f"derivatives/{participant}/eeg/{participant}_task-eyesclosed_eeg.set"
        entry = by_path.get(rel)
        if entry is None:
            raise SystemExit(f"NEMAR manifest does not contain the expected denoised recording: {rel}")
        downloads.append((participant, row["Group"].strip(), entry, OUTPUT / rel))

    total_bytes = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(download, entry["url"], destination, entry["size"]):
                   (participant, group, entry["size"], destination)
                   for participant, group, entry, destination in downloads}
        for future in as_completed(futures):
            participant, group, size, destination = futures[future]
            future.result()
            total_bytes += size
            print(f"Ready {participant} ({group}): {destination}", flush=True)

    provenance = {
        "source": "NEMAR on004504 v1.0.0",
        "doi": "10.82901/nemar.on004504",
        "license": "CC0 as listed by NEMAR",
        "groups_downloaded": sorted(allowed_groups),
        "participants_downloaded": len(selected),
        "recording_bytes": total_bytes,
        "manifest_url": manifest_url,
    }
    (OUTPUT / "download_metadata.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"Downloaded metadata and {len(selected)} denoised EEG recordings to {OUTPUT}")


if __name__ == "__main__":
    main()
