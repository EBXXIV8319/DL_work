import torch


TARGET_ACCURACY = 0.80


@torch.no_grad()
def evaluate(model, loader, device, *, report=print):
    model.eval()
    correct_pred = [0] * 10
    total_pred = [0] * 10

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        predictions = model(images).argmax(dim=1).tolist()
        for label, prediction in zip(labels.tolist(), predictions):
            total_pred[label] += 1
            correct_pred[label] += int(label == prediction)

    total = sum(total_pred)
    if total == 0:
        raise ValueError("Cannot evaluate an empty dataset.")

    for label, count in enumerate(total_pred):
        if count:
            report(f"Accuracy for class {label}: {correct_pred[label] / count:.2%}")

    accuracy = sum(correct_pred) / total
    report(f"Accuracy of the network on the {total} images: {accuracy:.2%}")
    return accuracy


def require_target(accuracy, split):
    if accuracy <= TARGET_ACCURACY:
        raise RuntimeError(
            f"{split} accuracy {accuracy:.4%} must be greater than {TARGET_ACCURACY:.0%}."
        )
