import argparse
import csv
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from PIL import Image

from dataset import (
    DATA_DIR,
    GESTURES,
    IMAGE_FORMATS,
    MANIFEST_FIELDS,
    MANIFEST_PATH,
    PHOTOS_PER_GROUP,
    SESSION_SPLITS,
    PhotoSample,
    decode_photo,
    distances_for_session,
    read_photo,
    validate_samples,
)


def check_subdirectories(directory: Path, expected) -> None:
    expected = set(expected)
    names = {path.name for path in directory.iterdir() if path.is_dir()}
    missing = sorted(expected - names)
    unexpected = sorted(names - expected)
    if missing or unexpected:
        raise ValueError(f"{directory}: missing folders {missing}, unexpected folders {unexpected}")


def scan_photos(data_dir: Path) -> list[PhotoSample]:
    photos_dir = data_dir / "photos"
    check_subdirectories(photos_dir, SESSION_SPLITS)
    samples = []
    incomplete = []

    for session, split in SESSION_SPLITS.items():
        session_dir = photos_dir / session
        check_subdirectories(session_dir, GESTURES)
        distances = distances_for_session(session)
        for gesture in GESTURES:
            gesture_dir = session_dir / gesture
            check_subdirectories(gesture_dir, (str(distance) for distance in distances))
            for distance in distances:
                group_dir = gesture_dir / str(distance)
                entries = tuple(group_dir.iterdir())
                if any(path.is_dir() for path in entries):
                    raise ValueError(f"{group_dir}: expected photo files, found a nested folder")
                images = sorted(
                    path for path in entries
                    if path.is_file() and path.suffix.lower() in IMAGE_FORMATS
                )
                if len(images) != PHOTOS_PER_GROUP:
                    incomplete.append(f"{group_dir.relative_to(data_dir)} has {len(images)}")
                    continue
                for image in images:
                    relative = image.relative_to(data_dir).as_posix()
                    try:
                        contents, digest = read_photo(data_dir, relative)
                        decode_photo(contents, relative)
                    except (OSError, ValueError, Image.DecompressionBombError) as error:
                        raise ValueError(f"{relative}: {error}") from error
                    samples.append(PhotoSample(relative, session, gesture, distance, split, digest))

    if incomplete:
        first = "; ".join(incomplete[:8])
        raise ValueError(
            f"Expected {PHOTOS_PER_GROUP} JPG/JPEG/PNG photos per group. "
            f"{len(incomplete)} incomplete group(s): {first}"
        )
    validate_samples(samples)
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate photos and write their label manifest.")
    parser.parse_args()
    data_dir = DATA_DIR.resolve()
    try:
        samples = scan_photos(data_dir)
        target = data_dir / MANIFEST_PATH.name
        if target.is_symlink():
            raise ValueError(f"Manifest must be a regular file: {target}")
        with target.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=MANIFEST_FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(asdict(sample) for sample in samples)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Unable to prepare the manifest: {error}\n")

    counts = Counter(sample.split for sample in samples)
    sizes = ", ".join(f"{split}={counts[split]}" for split in ("train", "val", "test"))
    print(f"Wrote {len(samples)} labels to {target} ({sizes})")


if __name__ == "__main__":
    main()
