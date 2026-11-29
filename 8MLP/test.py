import logging
from pathlib import Path

import torch
from linear import Net
from evaluate import evaluate
from torchvision import datasets
from torchvision.transforms import v2


logger = logging.getLogger(__name__)
LOG_PATH = Path(__file__).resolve().with_name("test.log")


def main():
    logger.info("Run started | log=%s", LOG_PATH)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    transform = v2.Compose(
        [v2.ToImage(),v2.ToDtype(torch.float32,scale=True)]
    )
    batch_size = 4

    checkpoint = Path("net.pt")
    logger.info("Loading checkpoint | path=%s | device=%s", checkpoint.resolve(), device)
    net = Net().to(device)
    net.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=device))
    net.eval()

    logger.info("Loading MNIST test data")
    testset = datasets.MNIST(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )
    testloader = torch.utils.data.DataLoader(testset,batch_size=batch_size,shuffle=False,num_workers=8)

    logger.info(
        "Evaluating MNIST test set | samples=%d | batch_size=%d | num_workers=%d",
        len(testloader.dataset), testloader.batch_size, testloader.num_workers,
    )
    evaluate(net, testloader, device, report=logger.info)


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