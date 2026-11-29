import logging

import torch
import torch.optim as optim

from evaluate import evaluate, require_target
from linear import Linear, Net
from mnist import CHECKPOINT, PROJECT_DIR, load_mnist, make_loader


logger = logging.getLogger(__name__)
LOG_PATH = PROJECT_DIR / "train.log"


def train(net, trainloader, device):
    epochs = 10
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = optim.Adam(net.parameters(), lr=0.001)
    settings = optimizer.param_groups[0]
    depth = sum(isinstance(layer, Linear) for layer in net.modules())

    logger.info(
        "Training started | model=%s | linear_layers=%d | width=%d | "
        "blocks=%d | residual_scale=%g | epochs=%d | batch_size=%d | "
        "samples=%d | num_workers=%d | seed=%d",
        type(net).__name__, depth, net.width, len(net.blocks), net.residual_scale,
        epochs, trainloader.batch_size, len(trainloader.dataset),
        trainloader.num_workers, torch.initial_seed(),
    )
    logger.info(
        "Optimizer=%s | lr=%g | betas=%s | eps=%g | weight_decay=%g | loss=%s",
        type(optimizer).__name__, settings["lr"], settings["betas"],
        settings["eps"], settings["weight_decay"], type(criterion).__name__,
    )

    net.train()
    for epoch in range(1, epochs + 1):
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
                    epoch, epochs, step, len(trainloader), epoch_loss.item() / samples_seen,
                )

        logger.info(
            "Epoch %d/%d finished | mean_loss=%.6f",
            epoch, epochs, epoch_loss.item() / samples_seen,
        )


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info("Run started | log=%s | device=%s", LOG_PATH, device)

    trainset = load_mnist(train=True)
    logger.info("Loaded MNIST training data | root=%s | samples=%d", trainset.root, len(trainset))
    has_checkpoint = CHECKPOINT.is_file()

    if not has_checkpoint:
        torch.manual_seed(42)
    net = Net().to(device)
    if has_checkpoint:
        logger.info("Evaluating existing checkpoint | path=%s", CHECKPOINT)
        net.load_state_dict(torch.load(CHECKPOINT, weights_only=True, map_location=device))
    else:
        trainloader = make_loader(trainset, device, shuffle=True)
        train(net, trainloader, device)

    logger.info("Evaluating the full MNIST training set")
    accuracy = evaluate(net, make_loader(trainset, device), device, report=logger.info)
    require_target(accuracy, "Training set")
    if not has_checkpoint:
        torch.save(net.state_dict(), CHECKPOINT)
        logger.info("Training finished | saved checkpoint=%s", CHECKPOINT)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8"),
        ],
    )
    try:
        main()
    except Exception:
        logger.exception("Run failed")
        raise
