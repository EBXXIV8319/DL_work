"""Dataset-level metrics for the two prediction tasks."""

import math

import torch

from model import NUM_CLASSES, denormalize_distance, multitask_loss


@torch.no_grad()
def evaluate(model, loader, device, *, collect_predictions=False):
    model.eval()
    sample_count = 0
    loss_sum = 0.0
    absolute_error_sum = 0.0
    squared_error_sum = 0.0
    confusion = torch.zeros(
        (NUM_CLASSES, NUM_CLASSES), dtype=torch.int64, device=device
    )
    predictions = []

    for images, labels, distance_cm, paths in loader:
        images = images.to(device)
        labels = labels.to(device)
        distance_cm = distance_cm.to(device).reshape(-1)
        logits, normalized_distance = model(images)

        batch_size = labels.numel()
        loss = multitask_loss(logits, normalized_distance, labels, distance_cm)
        loss_sum += loss.item() * batch_size
        sample_count += batch_size

        predicted_classes = logits.argmax(dim=1)
        class_pairs = labels * NUM_CLASSES + predicted_classes
        confusion += torch.bincount(
            class_pairs, minlength=NUM_CLASSES**2
        ).reshape(NUM_CLASSES, NUM_CLASSES)

        predicted_cm = denormalize_distance(normalized_distance).reshape(-1)
        errors = predicted_cm - distance_cm
        absolute_errors = errors.abs()
        absolute_error_sum += absolute_errors.sum().item()
        squared_error_sum += errors.square().sum().item()

        if collect_predictions:
            for path, true_class, predicted_class, target, predicted, absolute_error in zip(
                paths,
                labels.tolist(),
                predicted_classes.tolist(),
                distance_cm.tolist(),
                predicted_cm.tolist(),
                absolute_errors.tolist(),
                strict=True,
            ):
                predictions.append(
                    {
                        "path": str(path),
                        "true_class": true_class,
                        "predicted_class": predicted_class,
                        "target_cm": target,
                        "predicted_cm": predicted,
                        "absolute_error_cm": absolute_error,
                    }
                )

    if sample_count == 0:
        raise ValueError("Cannot evaluate an empty data loader.")

    matrix = confusion.tolist()
    correct = 0
    f1_sum = 0.0
    for class_index in range(NUM_CLASSES):
        true_positives = matrix[class_index][class_index]
        correct += true_positives
        actual_count = sum(matrix[class_index])
        predicted_count = sum(row[class_index] for row in matrix)
        denominator = actual_count + predicted_count
        if denominator:
            f1_sum += 2 * true_positives / denominator

    metrics = {
        "loss": loss_sum / sample_count,
        "accuracy": correct / sample_count,
        "mae_cm": absolute_error_sum / sample_count,
        "rmse_cm": math.sqrt(squared_error_sum / sample_count),
        "macro_f1": f1_sum / NUM_CLASSES,
        "confusion_matrix": matrix,
        "samples": sample_count,
    }
    if collect_predictions:
        metrics["predictions"] = predictions
    return metrics
