from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10
from torchvision.transforms import v2


DATA_DIR = Path(__file__).resolve().parent / "data"
BATCH_SIZE = 128
NUM_WORKERS = 4

PIXEL_MEAN = torch.tensor((0.4914, 0.4822, 0.4465)).reshape(3, 1, 1)
PIXEL_STD = torch.tensor((0.2470, 0.2435, 0.2616)).reshape(3, 1, 1)


def standardize(image):
    return (image - PIXEL_MEAN) / PIXEL_STD


def load_cifar(*, train, augment=False):
    transforms = [v2.ToImage()]
    if augment:
        transforms.extend((v2.RandomCrop(32, padding=4), v2.RandomHorizontalFlip()))
    transforms.extend((v2.ToDtype(torch.float32, scale=True), standardize))
    return CIFAR10(root=DATA_DIR, train=train, download=True, transform=v2.Compose(transforms))


def make_loader(dataset, device, *, batch_size=BATCH_SIZE, shuffle=False, seed=42):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        generator=generator,
        pin_memory=device.type == "cuda",
        persistent_workers=shuffle,
    )
