import torch
import torch.optim as optim

from evaluate import evaluate
from experiment import (
    EPOCHS, LEARNING_RATE, SEED, SGD_MOMENTUM,
    atomic_output, run_log, select_experiments, verify_settings,
)
from linear import Linear, Net
from mnist import load_mnist, make_loader


def make_optimizer(experiment, model):
    if experiment.optimizer == "Adam":
        return optim.Adam(model.parameters(), lr=LEARNING_RATE)
    return optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=SGD_MOMENTUM)


def train(net, trainloader, optimizer, device, logger):
    criterion = torch.nn.CrossEntropyLoss()
    net.train()
    epoch_losses = []
    for epoch in range(1, EPOCHS + 1):
        epoch_loss = torch.zeros((), device=device)
        samples_seen = 0

        for step, (images, labels) in enumerate(trainloader, start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            loss = criterion(net(images), labels)
            loss.backward()
            optimizer.step()

            batch_samples = labels.numel()
            epoch_loss += loss.detach() * batch_samples
            samples_seen += batch_samples
            if step % 100 == 0:
                logger.info(
                    "Epoch %d/%d | batch %d/%d | mean_loss=%.6f",
                    epoch, EPOCHS, step, len(trainloader), epoch_loss.item() / samples_seen,
                )

        mean_loss = epoch_loss.item() / samples_seen
        epoch_losses.append(mean_loss)
        logger.info("Epoch %d/%d finished | mean_loss=%.6f", epoch, EPOCHS, mean_loss)
    return epoch_losses


def run_experiment(experiment, trainset, device):
    checkpoint_path = experiment.directory / "net.pt"
    with run_log(experiment.directory / "train.log") as logger:
        logger.info("Run started | settings=%s | device=%s", experiment.settings(), device)
        logger.info("MNIST training set | root=%s | samples=%d", trainset.root, len(trainset))

        torch.manual_seed(SEED)
        net = Net(
            initialization=experiment.initialization,
            activation=experiment.activation,
        ).to(device)
        evaluation_loader = make_loader(trainset, device)
        if checkpoint_path.is_file():
            logger.info("Evaluating existing checkpoint | path=%s", checkpoint_path)
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
            verify_settings(experiment, checkpoint)
            net.load_state_dict(checkpoint["model_state"])
            evaluate(net, evaluation_loader, device, report=logger.info)
            return

        # 各组复用初始化种子，并用独立的生成器复现批次顺序。
        generator = torch.Generator().manual_seed(SEED)
        trainloader = make_loader(trainset, device, shuffle=True, generator=generator)
        optimizer = make_optimizer(experiment, net)
        optimizer_settings = {key: value for key, value in optimizer.param_groups[0].items() if key != "params"}
        depth = sum(isinstance(layer, Linear) for layer in net.modules())
        logger.info(
            "Training started | linear_layers=%d | width=%d | blocks=%d | residual_scale=%g | loss=CrossEntropyLoss",
            depth, net.width, len(net.blocks), net.residual_scale,
        )
        logger.info("Optimizer=%s | options=%s", type(optimizer).__name__, optimizer_settings)

        epoch_losses = train(net, trainloader, optimizer, device, logger)
        logger.info("Evaluating the full MNIST training set")
        accuracy = evaluate(net, evaluation_loader, device, report=logger.info)
        checkpoint = {
            "settings": experiment.settings(),
            "optimizer_settings": optimizer_settings,
            "model_state": net.state_dict(),
            "epoch_losses": epoch_losses,
            "train_samples": len(trainset),
            "train_accuracy": accuracy,
        }
        with atomic_output(checkpoint_path, binary=True) as output:
            torch.save(checkpoint, output)
        logger.info("Training finished | saved checkpoint=%s", checkpoint_path)


def main():
    experiments = select_experiments("Train the MNIST optimizer, initialization, and activation experiments.")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    trainset = load_mnist(train=True)
    for experiment in experiments:
        run_experiment(experiment, trainset, device)


if __name__ == "__main__":
    main()
