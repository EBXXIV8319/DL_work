import logging

import torch

from evaluate import evaluate, require_target
from linear import Net
from mnist import CHECKPOINT, PROJECT_DIR, load_mnist, make_loader


logger = logging.getLogger(__name__)
LOG_PATH = PROJECT_DIR / "test.log"


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info("Run started | log=%s | device=%s", LOG_PATH, device)
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"{CHECKPOINT} is missing. Run train.py first.")

    logger.info("Loading checkpoint | path=%s", CHECKPOINT)
    net = Net().to(device)
    net.load_state_dict(torch.load(CHECKPOINT, weights_only=True, map_location=device))

    testset = load_mnist(train=False)
    testloader = make_loader(testset, device)
    logger.info(
        "Evaluating MNIST test set | root=%s | samples=%d | batch_size=%d | num_workers=%d",
        testset.root, len(testset), testloader.batch_size, testloader.num_workers,
    )
    accuracy = evaluate(net, testloader, device, report=logger.info)
    require_target(accuracy, "Test set")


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
