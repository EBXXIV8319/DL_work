import logging
from pathlib import Path

import torch
from linear import Linear, Net #网络
from evaluate import evaluate
import torch.optim as optim #优化器
from torchvision import datasets #数据集
from torchvision.transforms import v2 #数据集预处理变换


logger = logging.getLogger(__name__)
LOG_PATH = Path(__file__).resolve().with_name("train.log")


def main():
    logger.info("Run started | log=%s", LOG_PATH)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    transform = v2.Compose(
        [v2.ToImage(),v2.ToDtype(torch.float32,scale=True)]
    )
    batch_size = 4

    logger.info("Loading MNIST training data | device=%s", device)
    trainset = datasets.MNIST(
        root='./data',
        train=True,
        download=True,
        transform=transform
    )
    trainloader = torch.utils.data.DataLoader(trainset,batch_size=batch_size,shuffle=True,num_workers=8)

    checkpoint = Path("net.pt")
    if checkpoint.exists():
        logger.info("Evaluating existing checkpoint | path=%s", checkpoint.resolve())
        net = Net()
        net.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=device))
        net = net.to(device)
        evaluate(net, trainloader, device, report=logger.info)
    else:
        train(trainloader, device)


def train(trainloader, device):
    net = Net()
    net = net.to(device)

    criterion = torch.nn.CrossEntropyLoss() #交叉熵损失
    optimizer = optim.SGD(net.parameters(),lr=0.001,momentum=0.9)

    epochs = 10
    layers = [module for module in net.modules() if isinstance(module, Linear)]
    widths = [layers[0].in_features, *(layer.out_features for layer in layers)]
    settings = optimizer.param_groups[0]
    logger.info(
        "Training started | model=%s | widths=%s | epochs=%d | batch_size=%d | "
        "samples=%d | num_workers=%d | seed=%d",
        type(net).__name__, widths, epochs, trainloader.batch_size,
        len(trainloader.dataset), trainloader.num_workers, torch.initial_seed(),
    )
    logger.info(
        "Optimizer=%s | lr=%g | momentum=%g | weight_decay=%g | loss=%s",
        type(optimizer).__name__, settings["lr"], settings["momentum"],
        settings["weight_decay"], type(criterion).__name__,
    )

    for epoch in range(1, epochs + 1):
        epoch_loss = torch.zeros((), device=device)
        samples_seen = 0
        for step, (inputs, labels) in enumerate(trainloader, start=1):
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = net(inputs)

            loss = criterion(outputs,labels)
            loss.backward()
            optimizer.step()

            batch_samples = labels.numel()
            epoch_loss += loss.detach() * batch_samples
            samples_seen += batch_samples
            if step % 2000 == 0:
                logger.info(
                    "Epoch %d/%d | batch %d/%d | mean_loss=%.6f",
                    epoch, epochs, step, len(trainloader), epoch_loss.item() / samples_seen,
                )

        logger.info(
            "Epoch %d/%d finished | mean_loss=%.6f",
            epoch, epochs, epoch_loss.item() / samples_seen,
        )

    checkpoint = Path("net.pt")
    torch.save(net.state_dict(), checkpoint)
    logger.info("Training finished | saved checkpoint=%s", checkpoint.resolve())

    logger.info("Evaluating the training set")
    evaluate(net, trainloader, device, report=logger.info)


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