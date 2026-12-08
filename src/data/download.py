"""HAM10000 acquisition from Harvard Dataverse.

The dataset record (DOI 10.7910/DVN/DBW86T, version 4.0) is published under
**CC BY-NC 4.0**.  The team verified the licence and recorded the wording,
date and checksums in ``data/README.md``.  This script therefore requires the
explicit ``--accept-cc-by-nc`` flag before downloading anything; it refuses to
silently substitute a Kaggle copy or any other dataset.

Files downloaded:
* ``HAM10000_metadata.tab`` — metadata;
* ``HAM10000_images_part_1.zip`` and ``HAM10000_images_part_2.zip`` — images.

The images are never committed to Git (see .gitignore).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import requests

from config import config
from src.utils.logging_config import get_logger

LOGGER = get_logger("dermacheck.download")

DATASET_DOI = "doi:10.7910/DVN/DBW86T"
DATASET_URL = "https://doi.org/10.7910/DVN/DBW86T"
DATAVERSE_API = "https://dataverse.harvard.edu/api"
LICENCE = "CC BY-NC 4.0 (Creative Commons Attribution-NonCommercial 4.0 International)"
REQUIRED_FILES = (
    "HAM10000_metadata.tab",
    "HAM10000_images_part_1.zip",
    "HAM10000_images_part_2.zip",
)
CHECKSUM_PATH = config.HAM10000_DIR / "checksums.json"


def fetch_file_list(timeout: int = 60) -> List[Dict[str, object]]:
    """List the files attached to the dataset record."""

    response = requests.get(
        f"{DATAVERSE_API}/datasets/:persistentId/",
        params={"persistentId": DATASET_DOI},
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    version = payload["data"]["latestVersion"]
    files: List[Dict[str, object]] = []
    for entry in version.get("files", []):
        data_file = entry["dataFile"]
        files.append(
            {
                "id": int(data_file["id"]),
                "filename": str(data_file["filename"]),
                "size": int(data_file.get("filesize") or 0),
                "content_type": data_file.get("contentType"),
                "md5": entry.get("dataFile", {}).get("md5"),
            }
        )
    return files


def download_file(file_id: int, destination: Path, timeout: int = 600) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        LOGGER.info("Already present: %s", destination.name)
        return destination
    url = f"{DATAVERSE_API}/access/datafile/{file_id}"
    LOGGER.info("Downloading %s ...", destination.name)
    with requests.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        temporary = destination.with_suffix(destination.suffix + ".part")
        with temporary.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
        temporary.replace(destination)
    return destination


def sha256_of(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_images(zip_paths: Iterable[Path], images_dir: Path = config.IMAGES_DIR) -> int:
    """Extract image zips into a flat ``images/`` directory."""

    images_dir = Path(images_dir)
    images_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    for zip_path in zip_paths:
        zip_path = Path(zip_path)
        if not zip_path.exists():
            raise FileNotFoundError(zip_path)
        with zipfile.ZipFile(zip_path) as archive:
            for member in archive.infolist():
                if member.is_dir() or not member.filename.lower().endswith(
                    (".jpg", ".jpeg", ".png")
                ):
                    continue
                target = images_dir / Path(member.filename).name
                if target.exists():
                    continue
                with archive.open(member) as source, target.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                extracted += 1
    LOGGER.info("Extracted %d new image files", extracted)
    return extracted


def write_checksums(files: Iterable[Path], path: Path = CHECKSUM_PATH) -> Dict[str, str]:
    checksums = {Path(file).name: sha256_of(Path(file)) for file in files}
    path = Path(path)
    path.write_text(json.dumps(checksums, indent=2) + "\n", encoding="utf-8")
    return checksums


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Download HAM10000 from Harvard Dataverse")
    parser.add_argument(
        "--accept-cc-by-nc",
        action="store_true",
        help="Confirm that you have read and accept the CC BY-NC 4.0 dataset terms.",
    )
    parser.add_argument(
        "--dest", type=Path, default=config.HAM10000_DIR, help="Download directory"
    )
    parser.add_argument(
        "--list-only", action="store_true", help="Only print the Dataverse file list"
    )
    parser.add_argument(
        "--skip-images",
        action="store_true",
        help="Download metadata only (useful for a licensing review first).",
    )
    parser.add_argument(
        "--skip-extract", action="store_true", help="Do not extract image archives"
    )
    parser.add_argument(
        "--record-licence",
        action="store_true",
        help="Append the licence verification record to data/README.md",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    files = fetch_file_list()
    print(f"Dataset: {DATASET_URL}")
    print(f"Licence: {LICENCE}")
    for entry in files:
        print(f"  {entry['id']:>9}  {entry['filename']}  ({entry['size']} bytes)")
    if args.list_only:
        return 0

    if not args.accept_cc_by_nc:
        print(
            "\nRefusing to download: the dataset terms must be verified and "
            "accepted first.\nRe-run with --accept-cc-by-nc after reading "
            "https://doi.org/10.7910/DVN/DBW86T and data/README.md."
        )
        return 2

    destination = Path(args.dest)
    destination.mkdir(parents=True, exist_ok=True)
    wanted = set(REQUIRED_FILES)
    if args.skip_images:
        wanted = {"HAM10000_metadata.tab"}

    downloaded: List[Path] = []
    for entry in files:
        if entry["filename"] in wanted:
            downloaded.append(
                download_file(int(entry["id"]), destination / str(entry["filename"]))
            )

    checksums = write_checksums(downloaded)
    manifest = {
        "dataset": "HAM10000",
        "doi": DATASET_DOI,
        "source_url": DATASET_URL,
        "licence": LICENCE,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": checksums,
    }
    (destination / "download_record.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    if not args.skip_images and not args.skip_extract:
        extract_images(
            [destination / name for name in REQUIRED_FILES if name.endswith(".zip")]
        )

    if args.record_licence:
        record_path = config.PROJECT_ROOT / "data" / "README.md"
        with record_path.open("a", encoding="utf-8") as handle:
            handle.write(
                "\n### Automatic download record\n\n"
                f"- Downloaded at (UTC): {manifest['downloaded_at_utc']}\n"
                f"- Licence: {LICENCE}\n"
                f"- DOI: {DATASET_DOI}\n"
                f"- SHA-256: `{json.dumps(checksums)}`\n"
            )

    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
