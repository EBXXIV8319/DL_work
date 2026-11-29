import torch


TRAIN_TARGET = 0.90
TEST_TARGET = 0.50


@torch.no_grad()
def evaluate(model, loader, device, *, report=print):
    model.eval()
    class_names = loader.dataset.classes
    total = [0] * len(class_names)
    correct = [0] * len(class_names)

    for images, labels in loader:
        predictions = model(images.to(device, non_blocking=True)).argmax(dim=1).tolist()
        for label, prediction in zip(labels.tolist(), predictions):
            total[label] += 1
            correct[label] += int(label == prediction)

    num_samples = sum(total)
    if num_samples == 0:
        raise ValueError("Cannot evaluate an empty dataset.")
    for name, hits, count in zip(class_names, correct, total):
        if count:
            report(f"Accuracy for class {name}: {hits / count:.2%} ({hits}/{count})")

    num_correct = sum(correct)
    accuracy = num_correct / num_samples
    report(f"Accuracy on {num_samples} images: {accuracy:.2%} ({num_correct}/{num_samples})")
    return accuracy
