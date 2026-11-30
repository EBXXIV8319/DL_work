import csv
import json
import math

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from dataset import GESTURES, PhotoDataset
from evaluate import evaluate
from model import DISTANCE_CENTER_CM, DISTANCE_SCALE_CM, GestureDistanceNet, multitask_loss
from run import (
    BATCH_SIZE, HISTORY_FIELDS, LEARNING_RATE, RUNS_DIR, SEED, WEIGHT_DECAY,
    checkpoint_path, parse_args, read_dataset, run_log,
)


def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    samples = 0
    for images, labels, distances, _ in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        distances = distances.to(device, dtype=torch.float32, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits, normalized_distances = model(images)
        loss = multitask_loss(logits, normalized_distances, labels, distances)
        loss.backward()
        optimizer.step()
        batch_size = images.shape[0]
        total_loss += loss.detach().item() * batch_size
        samples += batch_size
    return total_loss / samples


def main():
    args = parse_args(training=True)
    run_dir = RUNS_DIR / args.run
    if run_dir.exists():
        raise FileExistsError(f"{run_dir} already exists. Choose a new --run name.")
    samples, digest = read_dataset()
    train_samples = [sample for sample in samples if sample.split == "train"]
    val_samples = [sample for sample in samples if sample.split == "val"]

    torch.manual_seed(SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    loader_options = {"batch_size": BATCH_SIZE, "pin_memory": device.type == "cuda"}
    clean_train_set = PhotoDataset(train_samples)
    train_set = clean_train_set.augmented_view()
    val_set = PhotoDataset(val_samples)
    order = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_set, shuffle=True, generator=order, **loader_options)
    clean_train_loader = DataLoader(clean_train_set, **loader_options)
    val_loader = DataLoader(val_set, **loader_options)

    model = GestureDistanceNet().to(device)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    run_dir.mkdir(parents=True)
    (run_dir / "checkpoints").mkdir()
    metadata = {
        "manifest_sha256": digest,
        "classes": list(GESTURES),
        "epochs": args.epochs,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "loss": "CrossEntropy + SmoothL1(beta=0.1)",
        "target": f"(distance_cm - {DISTANCE_CENTER_CM:g}) / {DISTANCE_SCALE_CM:g}",
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "device": str(device),
        "selection": "Minimum validation joint loss; ties use the earliest epoch.",
    }

    with run_log(run_dir / "train.log") as logger:
        logger.info("Run started | %s", metadata)
        best_epoch, best_loss = None, math.inf
        with (run_dir / "train_history.csv").open("x", encoding="utf-8", newline="") as history:
            writer = csv.DictWriter(history, fieldnames=HISTORY_FIELDS)
            writer.writeheader()
            for epoch in range(1, args.epochs + 1):
                update_loss = train_epoch(model, train_loader, optimizer, device)
                train = evaluate(model, clean_train_loader, device)
                val = evaluate(model, val_loader, device)
                row = {
                    "epoch": epoch, "update_loss": update_loss,
                    "train_loss": train["loss"], "train_accuracy": train["accuracy"],
                    "train_mae_cm": train["mae_cm"], "val_loss": val["loss"],
                    "val_accuracy": val["accuracy"], "val_mae_cm": val["mae_cm"],
                }
                if not all(math.isfinite(value) for value in row.values()):
                    raise RuntimeError(f"Non-finite metric at epoch {epoch}.")
                if val["loss"] < best_loss:
                    best_epoch, best_loss = epoch, val["loss"]
                with checkpoint_path(run_dir, epoch).open("xb") as output:
                    torch.save({"epoch": epoch, "model_state": model.state_dict()}, output)
                writer.writerow(row)
                history.flush()
                logger.info(
                    "Epoch %d/%d | update_loss=%.6f | train loss=%.6f accuracy=%.2f%% MAE=%.2f cm | "
                    "val loss=%.6f accuracy=%.2f%% MAE=%.2f cm",
                    epoch, args.epochs, update_loss, train["loss"], train["accuracy"] * 100,
                    train["mae_cm"], val["loss"], val["accuracy"] * 100, val["mae_cm"],
                )

        metadata["best_epoch"] = best_epoch
        metadata["best_val_loss"] = best_loss
        with (run_dir / "training.json").open("x", encoding="utf-8") as output:
            json.dump(metadata, output, indent=2)
            output.write("\n")
        logger.info("Selected epoch %d | validation loss=%.6f", best_epoch, best_loss)


if __name__ == "__main__":
    main()
