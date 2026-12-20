"""Download the UCI Bank Marketing dataset (Moro, Cortez and Rita, 2014; CC BY 4.0).

The UCI archive is a zip that contains two further zips. Only the one CSV we need is read
out of it by name, so nothing else from the archive touches the disk.
"""

import io
import logging
import zipfile
from pathlib import Path

import httpx

log = logging.getLogger(__name__)

DATASET_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
INNER_ZIP = "bank-additional.zip"
CSV_MEMBER = "bank-additional/bank-additional-full.csv"
RAW_FILENAME = "bank-additional-full.csv"


def extract_csv(archive_bytes: bytes) -> bytes:
    """Return the raw CSV bytes from the outer UCI archive."""
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as outer:
        inner_bytes = outer.read(INNER_ZIP)
    with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner:
        return inner.read(CSV_MEMBER)


def download_dataset(raw_dir: Path, *, force: bool = False, url: str = DATASET_URL) -> Path:
    """Download the dataset into `raw_dir` unless it is already there. Returns the CSV path."""
    target = raw_dir / RAW_FILENAME
    if target.exists() and not force:
        log.info("Already downloaded: %s", target)
        return target

    log.info("Downloading %s", url)
    response = httpx.get(url, follow_redirects=True, timeout=120)
    response.raise_for_status()

    raw_dir.mkdir(parents=True, exist_ok=True)
    target.write_bytes(extract_csv(response.content))
    log.info("Saved %s (%.1f MB)", target, target.stat().st_size / 1e6)
    return target
