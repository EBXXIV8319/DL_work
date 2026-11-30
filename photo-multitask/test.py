import csv
from datetime import datetime
import json
import math

import torch
from torch.utils.data import DataLoader

from dataset import DATA_DIR, GESTURES, PhotoDataset, photo_tensor
from evaluate import evaluate
from model import GestureDistanceNet, denormalize_distance
from run import (
    BATCH_SIZE, CURVE_FIELDS, HISTORY_FIELDS, RUNS_DIR,
    checkpoint_path, parse_args, read_dataset, run_log,
)


PREDICTION_FIELDS = (
    "path", "true_class", "predicted_class", "target_cm", "predicted_cm", "absolute_error_cm",
)


def load_training_metadata(run_dir):
    training_path = run_dir / "training.json"
    if not training_path.is_file():
        raise FileNotFoundError(f"Completed training metadata is missing: {training_path}.")
    training = json.loads(training_path.read_text(encoding="utf-8"))
    if training["classes"] != list(GESTURES):
        raise ValueError("The current class order differs from the one used for training.")
    epoch = training["best_epoch"]
    if not isinstance(epoch, int) or not 1 <= epoch <= training["epochs"]:
        raise ValueError(f"Invalid selected epoch in {training_path}.")
    return training


def load_epoch_weights(model, run_dir, epoch):
    path = checkpoint_path(run_dir, epoch)
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    if checkpoint["epoch"] != epoch:
        raise ValueError(f"Checkpoint metadata does not match epoch {epoch}.")
    model.load_state_dict(checkpoint["model_state"])


@torch.inference_mode()
def predict_image(run_dir, image_path, device):
    image_path = image_path.expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Image is not a file: {image_path}")
    training = load_training_metadata(run_dir)
    epoch = training["best_epoch"]
    model = GestureDistanceNet().to(device)
    load_epoch_weights(model, run_dir, epoch)
    model.eval()

    image = photo_tensor(image_path.read_bytes(), image_path.name).float().div_(255)
    logits, normalized_distance = model(image.unsqueeze(0).to(device))
    return {
        "selected_epoch": epoch,
        "image": str(image_path),
        "gesture": GESTURES[logits.argmax(dim=1).item()],
        "distance_cm": round(denormalize_distance(normalized_distance).item(), 2),
    }


def load_training(run_dir, expected_digest):
    training = load_training_metadata(run_dir)
    if training["manifest_sha256"] != expected_digest:
        raise ValueError("The current manifest differs from the one used for training.")

    with (run_dir / "train_history.csv").open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != list(HISTORY_FIELDS):
            raise ValueError("Unexpected training history columns.")
        history = [
            {"epoch": int(row["epoch"]), **{name: float(row[name]) for name in HISTORY_FIELDS[1:]}}
            for row in reader
        ]

    expected_epochs = list(range(1, training["epochs"] + 1))
    if not history or [row["epoch"] for row in history] != expected_epochs:
        raise ValueError("Completed epoch history does not match the training metadata.")
    if not all(math.isfinite(value) for row in history for value in row.values()):
        raise ValueError("Training history contains a non-finite value.")

    selected = min(history, key=lambda row: (row["val_loss"], row["epoch"]))
    if (selected["epoch"], selected["val_loss"]) != (training["best_epoch"], training["best_val_loss"]):
        raise ValueError("Recorded model selection does not match the validation history.")
    for epoch in expected_epochs:
        if not checkpoint_path(run_dir, epoch).is_file():
            raise FileNotFoundError(checkpoint_path(run_dir, epoch))
    return training, history


def distance_groups(predictions, seen_distances):
    groups = {"seen": [], "unseen": []}
    for prediction in predictions:
        name = "seen" if prediction["target_cm"] in seen_distances else "unseen"
        groups[name].append(prediction)
    return {
        name: {
            "samples": len(rows),
            "distances_cm": sorted({row["target_cm"] for row in rows}),
            "mae_cm": sum(row["absolute_error_cm"] for row in rows) / len(rows) if rows else None,
        }
        for name, rows in groups.items()
    }


def write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args(training=False)
    run_dir = RUNS_DIR / args.run
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.image is not None:
        result = predict_image(run_dir, args.image, device)
        print(json.dumps({"run": args.run, **result}, ensure_ascii=False, indent=2, allow_nan=False))
        return

    from outputs import write_curves, write_examples

    samples, digest = read_dataset()
    training, history = load_training(run_dir, digest)
    seen_distances = {sample.distance_cm for sample in samples if sample.split == "train"}
    test_samples = [sample for sample in samples if sample.split == "test"]

    test_set = PhotoDataset(test_samples)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, pin_memory=device.type == "cuda")
    model = GestureDistanceNet().to(device)
    output_dir = run_dir / "tests" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output_dir.mkdir(parents=True)
    best_epoch = training["best_epoch"]
    final = None
    curve_rows = []

    with run_log(output_dir / "test.log") as logger:
        logger.info(
            "Test started | run=%s | device=%s | samples=%d | selected epoch=%d | manifest=%s",
            args.run, device, len(test_set), best_epoch, digest,
        )
        for row in history:
            epoch = row["epoch"]
            load_epoch_weights(model, run_dir, epoch)
            metrics = evaluate(model, test_loader, device, collect_predictions=epoch == best_epoch)
            curve_rows.append({
                **{key: row[key] for key in CURVE_FIELDS if key in row},
                "test_accuracy": metrics["accuracy"], "test_mae_cm": metrics["mae_cm"],
            })
            logger.info("Epoch %d | test accuracy=%.2f%% | test MAE=%.2f cm",
                        epoch, metrics["accuracy"] * 100, metrics["mae_cm"])
            if epoch == best_epoch:
                final = metrics

        predictions = final["predictions"]
        subsets = distance_groups(predictions, seen_distances)
        write_csv(output_dir / "curves.csv", CURVE_FIELDS, curve_rows)
        write_csv(output_dir / "predictions.csv", PREDICTION_FIELDS, predictions)
        write_curves(curve_rows, output_dir)
        examples = write_examples(predictions, seen_distances, DATA_DIR, output_dir)
        write_csv(
            output_dir / "examples.csv", (*PREDICTION_FIELDS, "selection_reasons"),
            [{**row, "selection_reasons": ", ".join(row["selection_reasons"])} for row in examples],
        )
        result = {
            "run": args.run,
            "selected_epoch": best_epoch,
            "manifest_sha256": digest,
            "class_order": list(GESTURES),
            "test": {key: value for key, value in final.items() if key != "predictions"},
            "distance_groups": subsets,
            "examples": examples,
        }
        with (output_dir / "result.json").open("x", encoding="utf-8") as output:
            json.dump(result, output, indent=2, allow_nan=False)
            output.write("\n")
        logger.info(
            "Selected epoch %d | accuracy=%.2f%% | macro F1=%.4f | MAE=%.2f cm | RMSE=%.2f cm",
            best_epoch, final["accuracy"] * 100, final["macro_f1"], final["mae_cm"], final["rmse_cm"],
        )
        logger.info("Confusion matrix (true rows, predicted columns; order %s): %s",
                    GESTURES, final["confusion_matrix"])
        logger.info("Distance groups | %s", subsets)
        logger.info("Test outputs saved to %s", output_dir)


if __name__ == "__main__":
    main()
