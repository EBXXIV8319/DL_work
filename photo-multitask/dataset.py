import csv
import hashlib
import io
import re
from collections import Counter
from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
MANIFEST_PATH = DATA_DIR / "manifest.csv"
GESTURES = ("hands_down", "one_hand_up", "both_hands_up")
BASE_DISTANCES = (50, 80, 110, 140, 170)
TEST_DISTANCES = (50, 65, 110, 155, 170)
SESSION_SPLITS = {
    "train_01": "train",
    "train_02": "train",
    "train_03": "train",
    "train_04": "train",
    "val_01": "val",
    "test_01": "test",
}
MANIFEST_FIELDS = ("path", "session", "gesture", "distance_cm", "split", "sha256")
IMAGE_FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}
PHOTOS_PER_GROUP = 4
IMAGE_SIZE = 128


@dataclass(frozen=True)
class PhotoSample:
    path: str
    session: str
    gesture: str
    distance_cm: int
    split: str
    sha256: str


def distances_for_session(session: str) -> tuple[int, ...]:
    return TEST_DISTANCES if SESSION_SPLITS[session] == "test" else BASE_DISTANCES


def validate_samples(samples: Sequence[PhotoSample]) -> None:
    expected = {
        (session, gesture, distance)
        for session in SESSION_SPLITS
        for gesture in GESTURES
        for distance in distances_for_session(session)
    }
    counts = Counter()
    files = set()
    by_digest = {}

    for sample in samples:
        group = (sample.session, sample.gesture, sample.distance_cm)
        if group not in expected or sample.split != SESSION_SPLITS[sample.session]:
            raise ValueError(f"Unexpected session, gesture, distance, or split for {sample.path!r}")

        parts = sample.path.split("/")
        want = ["photos", sample.session, sample.gesture, str(sample.distance_cm)]
        if (
            len(parts) != 5
            or parts[:4] != want
            or any(char in parts[-1] for char in ("\\", "\x00", "\r", "\n"))
            or PurePosixPath(parts[-1]).suffix.lower() not in IMAGE_FORMATS
        ):
            raise ValueError(f"Invalid photo path for {group}: {sample.path!r}")
        if sample.path in files:
            raise ValueError(f"Repeated photo path: {sample.path}")
        if re.fullmatch(r"[0-9a-f]{64}", sample.sha256) is None:
            raise ValueError(f"Invalid SHA-256 for {sample.path}")

        previous = by_digest.setdefault(sample.sha256, sample)
        if previous.split != sample.split:
            raise ValueError(
                f"Identical photos across splits: {previous.path} and {sample.path}"
            )
        files.add(sample.path)
        counts[group] += 1

    incomplete = [
        f"{session}/{gesture}/{distance} has {counts[session, gesture, distance]}"
        for session, gesture, distance in sorted(expected)
        if counts[session, gesture, distance] != PHOTOS_PER_GROUP
    ]
    if incomplete:
        first = "; ".join(incomplete[:8])
        raise ValueError(
            f"Expected {PHOTOS_PER_GROUP} photos per group. "
            f"{len(incomplete)} incomplete group(s): {first}"
        )


def load_manifest(path: Path = MANIFEST_PATH) -> list[PhotoSample]:
    path = Path(path)
    samples = []
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if tuple(reader.fieldnames or ()) != MANIFEST_FIELDS:
            raise ValueError(f"{path}: expected CSV columns {', '.join(MANIFEST_FIELDS)}")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path}:{reader.line_num}: wrong number of CSV fields")
            try:
                distance = int(row["distance_cm"])
                if row["distance_cm"] != str(distance):
                    raise ValueError
            except ValueError as error:
                raise ValueError(
                    f"{path}:{reader.line_num}: distance_cm must be a decimal integer"
                ) from error
            samples.append(
                PhotoSample(
                    path=row["path"],
                    session=row["session"],
                    gesture=row["gesture"],
                    distance_cm=distance,
                    split=row["split"],
                    sha256=row["sha256"],
                )
            )
    validate_samples(samples)
    return samples


def read_photo(data_dir: Path, path: str) -> tuple[bytes, str]:
    root = Path(data_dir).resolve()
    if not PurePosixPath(path).is_relative_to("photos") or ".." in PurePosixPath(path).parts:
        raise ValueError(f"Photo path must be relative to the photos directory: {path!r}")
    location = (root / path).resolve(strict=True)
    if not location.is_relative_to(root):
        raise ValueError(f"Photo path resolves outside the data directory: {path!r}")
    contents = location.read_bytes()
    return contents, hashlib.sha256(contents).hexdigest()


def decode_photo(contents: bytes, path: str) -> Image.Image:
    expected_format = IMAGE_FORMATS.get(PurePosixPath(path).suffix.lower())
    with Image.open(io.BytesIO(contents)) as source:
        if source.format != expected_format:
            raise ValueError(f"Image format does not match the filename: {path}")
        source.load()
        return ImageOps.exif_transpose(source).convert("RGB")


def photo_tensor(contents: bytes, path: str) -> torch.Tensor:
    image = decode_photo(contents, path)
    image = ImageOps.pad(
        image, (IMAGE_SIZE, IMAGE_SIZE), method=Image.Resampling.BILINEAR, color=0
    )
    return TF.pil_to_tensor(image)


class PhotoDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[PhotoSample],
        *,
        augment: bool = False,
        data_dir: Path = DATA_DIR,
    ):
        self.samples = tuple(samples)
        self.augment = augment
        self.images = []
        for sample in self.samples:
            contents, digest = read_photo(data_dir, sample.path)
            if digest != sample.sha256:
                raise ValueError(f"Photo no longer matches the manifest: {sample.path}")
            self.images.append(photo_tensor(contents, sample.path))

    def augmented_view(self):
        # 复用相同的缓存图像，干净评估和训练各自使用独立增强开关。
        view = copy(self)
        view.augment = True
        return view

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, float, str]:
        sample = self.samples[index]
        image = self.images[index].to(torch.float32).div_(255)
        if self.augment:
            flip, brightness, contrast = torch.rand(3).tolist()
            if flip < 0.5:
                image = TF.hflip(image)
            image = TF.adjust_brightness(image, 0.9 + 0.2 * brightness)
            image = TF.adjust_contrast(image, 0.9 + 0.2 * contrast)
        return image, GESTURES.index(sample.gesture), float(sample.distance_cm), sample.path
