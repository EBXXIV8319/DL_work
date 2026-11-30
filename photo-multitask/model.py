"""Shared CNN for gesture classification and distance regression."""

from torch import Tensor, nn
from torch.nn import functional as F


NUM_CLASSES = 3
DISTANCE_CENTER_CM = 50.0
DISTANCE_SCALE_CM = 120.0


def normalize_distance(distance_cm: Tensor | float) -> Tensor | float:
    return (distance_cm - DISTANCE_CENTER_CM) / DISTANCE_SCALE_CM


def denormalize_distance(normalized: Tensor | float) -> Tensor | float:
    return normalized * DISTANCE_SCALE_CM + DISTANCE_CENTER_CM


class GestureDistanceNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(64, 96, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(96, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(),
        )
        self.gesture_head = nn.Linear(128, NUM_CLASSES)
        self.distance_head = nn.Linear(128, 1)

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor]:
        features = self.features(images)
        return self.gesture_head(features), self.distance_head(features)


def multitask_loss(
    logits: Tensor,
    predicted_normalized_distance: Tensor,
    labels: Tensor,
    distance_cm: Tensor,
) -> Tensor:
    normalized_target = normalize_distance(distance_cm)
    normalized_target = normalized_target.to(dtype=predicted_normalized_distance.dtype)
    normalized_target = normalized_target.reshape_as(predicted_normalized_distance)
    return F.cross_entropy(logits, labels) + F.smooth_l1_loss(
        predicted_normalized_distance, normalized_target, beta=0.1
    )
