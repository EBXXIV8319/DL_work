import argparse
import logging
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from models import MODELS


PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"
EPOCHS = 120
SEED = 42
WEIGHT_DECAY = 0.01


def parse_args(*, training):
    description = "Train CIFAR-10 models." if training else "Evaluate CIFAR-10 models."
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", choices=("all", *MODELS), default="all")
    if training:
        parser.add_argument("--epochs", type=int, default=EPOCHS)
        parser.add_argument("--resume", action="store_true", help="Train for additional epochs from the checkpoint.")
    args = parser.parse_args()
    if training and args.epochs < 1:
        parser.error("--epochs must be positive")
    return args


def selected_models(selection):
    return tuple(MODELS) if selection == "all" else (selection,)


def select_device():
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        return torch.device("cuda:0")
    return torch.device("cpu")


def load_checkpoint(path, model_name):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    if checkpoint["model"] != model_name:
        raise ValueError(f"{path} does not contain the {model_name} model.")
    return checkpoint


@contextmanager
def atomic_output(path, *, binary=False):
    options = {"mode": "wb"} if binary else {"mode": "w", "encoding": "utf-8"}
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False, **options) as output:
        yield output
    Path(output.name).replace(path)


@contextmanager
def run_log(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    with path.open("a", encoding="utf-8") as log_file:
        handlers = (logging.StreamHandler(), logging.StreamHandler(log_file))
        for handler in handlers:
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        try:
            yield logger
        except Exception:
            logger.exception("Run failed")
            raise
        finally:
            for handler in handlers:
                logger.removeHandler(handler)
                handler.close()
