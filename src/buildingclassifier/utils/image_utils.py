"""Image-path metadata and output serialization helpers.

The helpers in this module handle dataset discovery, year parsing, and output
file writing for the CLI and orchestrator.
They do not run model inference or scoring logic.
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

from buildingclassifier.types import ImageInput, LocationInput

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_YEAR_PATTERN = re.compile(r"(19\d{2}|20\d{2})")


def parse_year_from_name(name: str) -> int | None:
    """Extract a valid year token from a file name.

    Parameters
    ----------
    name:
        File stem or filename to inspect for a four-digit year.

    Returns
    -------
    int | None
        Parsed year when present, otherwise None.
    """
    match = _YEAR_PATTERN.search(name)
    if not match:
        return None
    year = int(match.group(1))
    if 1900 <= year <= 2100:
        return year
    return None


def infer_location_id(image_path: Path, data_root: Path) -> str:
    """Infer location identifier from dataset folder hierarchy.

    Parameters
    ----------
    image_path:
        Absolute path to an image.
    data_root:
        Root directory of the dataset.

    Returns
    -------
    str
        Location identifier inferred from the first relative folder segment.
    """
    try:
        relative = image_path.relative_to(data_root)
        if len(relative.parts) >= 2:
            return relative.parts[0]
    except ValueError:
        pass

    parent_name = image_path.parent.name.strip()
    return parent_name or "unknown_location"


def discover_images(data_dir: str | Path) -> list[Path]:
    """Recursively discover supported image files under a directory.

    Parameters
    ----------
    data_dir:
        Dataset root directory.

    Returns
    -------
    list[Path]
        Sorted image file paths.
    """
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Data directory does not exist: {root}")

    images = [path for path in root.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS]
    images.sort()
    return images


def load_locations_from_data_dir(data_dir: str | Path) -> list[LocationInput]:
    """Group dataset images into location inputs.

    Parameters
    ----------
    data_dir:
        Dataset root with nested location folders.

    Returns
    -------
    list[LocationInput]
        Location batches with sorted image metadata.
    """
    root = Path(data_dir)
    grouped: dict[str, list[ImageInput]] = defaultdict(list)

    for image_path in discover_images(root):
        location_id = infer_location_id(image_path=image_path, data_root=root)
        year = parse_year_from_name(image_path.stem) or parse_year_from_name(image_path.name)
        grouped[location_id].append(
            ImageInput(path=str(image_path), year=year, image_id=image_path.stem)
        )

    locations: list[LocationInput] = []
    for location_id, images in sorted(grouped.items(), key=lambda item: item[0]):
        sorted_images = sorted(
            images, key=lambda item: (item.year is None, item.year, item.image_id)
        )
        locations.append(LocationInput(location_id=location_id, images=sorted_images))
    return locations


def ensure_dir(path: str | Path) -> Path:
    """Ensure a directory exists.

    Parameters
    ----------
    path:
        Target directory path.

    Returns
    -------
    Path
        Existing or newly created directory path.
    """
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def write_jsonl(records: Iterable[dict[str, object]], output_path: str | Path) -> None:
    """Write JSON-serializable records as JSONL.

    Parameters
    ----------
    records:
        Iterable of record dictionaries.
    output_path:
        Output file path for JSONL content.

    Returns
    -------
    None
    """
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_predictions_csv(rows: Sequence[dict[str, object]], output_path: str | Path) -> None:
    """Write location-level prediction rows to CSV.

    Parameters
    ----------
    rows:
        Prediction row dictionaries.
    output_path:
        Target CSV file path.

    Returns
    -------
    None
    """
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        fieldnames = ["location_id", "prediction", "image_count", "total_weight"]
    else:
        ordered = ["location_id", "prediction", "image_count", "total_weight"]
        dynamic = sorted({key for row in rows for key in row.keys()} - set(ordered))
        fieldnames = ordered + dynamic

    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
