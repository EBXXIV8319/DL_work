import json

from cifar import load_cifar, make_loader
from evaluate import TEST_TARGET, TRAIN_TARGET, evaluate
from models import build_model
from run import (
    RESULTS_DIR, atomic_output, load_checkpoint, parse_args,
    run_log, select_device, selected_models,
)


def run_testing(name, test_loader, device):
    output_dir = RESULTS_DIR / name
    checkpoint_path = output_dir / "net.pt"
    with run_log(output_dir / "test.log") as logger:
        logger.info("Run started | model=%s | device=%s | checkpoint=%s", name, device, checkpoint_path)
        checkpoint = load_checkpoint(checkpoint_path, name)
        model = build_model(name, device)
        model.load_state_dict(checkpoint["model_state"])
        logger.info(
            "Evaluating CIFAR-10 test set | epochs=%d | samples=%d | root=%s | batch_size=%d | num_workers=%d",
            checkpoint["epochs"], len(test_loader.dataset), test_loader.dataset.root,
            test_loader.batch_size, test_loader.num_workers,
        )
        accuracy = evaluate(model, test_loader, device, report=logger.info)

        train_accuracy = checkpoint["train_accuracy"]
        train_passed = train_accuracy > TRAIN_TARGET
        test_passed = accuracy > TEST_TARGET
        result = {
            "model": name,
            "epochs": checkpoint["epochs"],
            "parameters": checkpoint["parameters"],
            "training_seconds": checkpoint["training_seconds"],
            "train_samples": checkpoint["train_samples"],
            "train_accuracy": train_accuracy,
            "train_passed": train_passed,
            "test_samples": len(test_loader.dataset),
            "test_accuracy": accuracy,
            "test_passed": test_passed,
            "passed": train_passed and test_passed,
        }
        with atomic_output(output_dir / "result.json") as output:
            json.dump(result, output, indent=2)
            output.write("\n")

        logger.info(
            "Final gates | train=%.4f%% (required > %.0f%%) | test=%.4f%% (required > %.0f%%) | passed=%s",
            train_accuracy * 100, TRAIN_TARGET * 100, accuracy * 100, TEST_TARGET * 100, result["passed"],
        )
        return result["passed"]


def main():
    args = parse_args(training=False)
    names = selected_models(args.model)
    missing = [name for name in names if not (RESULTS_DIR / name / "net.pt").is_file()]
    if missing:
        raise FileNotFoundError("Run train.py first for: " + ", ".join(missing))

    device = select_device()
    test_loader = make_loader(load_cifar(train=False), device)
    failures = [name for name in names if not run_testing(name, test_loader, device)]
    if failures:
        raise SystemExit("Train > 90% and test > 50% required for: " + ", ".join(failures))


if __name__ == "__main__":
    main()
