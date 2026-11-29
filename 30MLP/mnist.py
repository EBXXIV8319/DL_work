from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2
import torch


PROJECT_DIR = Path(__file__).resolve().parent
CHECKPOINT = PROJECT_DIR / "net.pt"
BATCH_SIZE = 128
NUM_WORKERS = 4


def load_mnist(*, train):
    shared_root = PROJECT_DIR.parent / "8MLP" / "data"
    raw = shared_root / "MNIST" / "raw"
    required_files = (
        "train-images-idx3-ubyte",
        "train-labels-idx1-ubyte",
        "t10k-images-idx3-ubyte",
        "t10k-labels-idx1-ubyte",
    )
    has_shared_cache = all((raw / name).is_file() for name in required_files)
    root = shared_root if has_shared_cache else PROJECT_DIR / "data"
    transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
    return datasets.MNIST(
        root=root,
        train=train,
        download=not has_shared_cache,
        transform=transform,
    )


def make_loader(dataset, device, *, shuffle=False):
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )
