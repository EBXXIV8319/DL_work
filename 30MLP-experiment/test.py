import json

import torch

from evaluate import evaluate
from experiment import atomic_output, run_log, select_experiments, verify_settings
from linear import Net
from mnist import load_mnist, make_loader


def run_experiment(experiment, testloader, device):
    checkpoint_path = experiment.directory / "net.pt"
    with run_log(experiment.directory / "test.log") as logger:
        logger.info("Run started | settings=%s | device=%s", experiment.settings(), device)
        logger.info("Loading checkpoint | path=%s", checkpoint_path)
        checkpoint = torch.load(checkpoint_path, weights_only=True, map_location=device)
        verify_settings(experiment, checkpoint)
        net = Net(
            initialization=experiment.initialization,
            activation=experiment.activation,
        ).to(device)
        net.load_state_dict(checkpoint["model_state"])

        logger.info(
            "Evaluating MNIST test set | root=%s | samples=%d | batch_size=%d | num_workers=%d",
            testloader.dataset.root, len(testloader.dataset),
            testloader.batch_size, testloader.num_workers,
        )
        accuracy = evaluate(net, testloader, device, report=logger.info)
        result = {
            "settings": checkpoint["settings"],
            "optimizer_settings": checkpoint["optimizer_settings"],
            "epoch_losses": checkpoint["epoch_losses"],
            "train_samples": checkpoint["train_samples"],
            "train_accuracy": checkpoint["train_accuracy"],
            "test_samples": len(testloader.dataset),
            "test_accuracy": accuracy,
        }
        result_path = experiment.directory / "result.json"
        with atomic_output(result_path) as output:
            json.dump(result, output, indent=2)
            output.write("\n")
        logger.info("Test finished | saved result=%s", result_path)


def main():
    experiments = select_experiments("Evaluate the trained MNIST experiments.")
    missing = [experiment.name for experiment in experiments if not (experiment.directory / "net.pt").is_file()]
    if missing:
        raise FileNotFoundError(f"Run train.py first for: {', '.join(missing)}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    testloader = make_loader(load_mnist(train=False), device)
    for experiment in experiments:
        run_experiment(experiment, testloader, device)


if __name__ == "__main__":
    main()
