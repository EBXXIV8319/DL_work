import argparse
from contextlib import contextmanager
import hashlib
import logging
from pathlib import Path
import re

from dataset import MANIFEST_PATH, PROJECT_DIR, load_manifest


RUNS_DIR = PROJECT_DIR / "runs"
SEED = 42
EPOCHS = 50
BATCH_SIZE = 16
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001

HISTORY_FIELDS = (
    "epoch", "update_loss", "train_loss", "train_accuracy", "train_mae_cm",
    "val_loss", "val_accuracy", "val_mae_cm",
)
CURVE_FIELDS = (
    "epoch", "train_accuracy", "val_accuracy", "test_accuracy",
    "train_mae_cm", "val_mae_cm", "test_mae_cm",
)


def run_name(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value):
        raise argparse.ArgumentTypeError("Use up to 64 letters, digits, underscores or hyphens.")
    return value


def parse_args(*, training):
    description = "Train gesture classification and distance regression."
    if not training:
        description = "Evaluate saved epochs or predict the gesture and distance for one photo."
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--run", type=run_name, default="baseline")
    if training:
        parser.add_argument("--epochs", type=int, default=EPOCHS)
    else:
        parser.add_argument(
            "--image", type=Path,
            help="Path to one JPG, JPEG or PNG photo to predict using the selected checkpoint.",
        )
    args = parser.parse_args()
    if training and args.epochs < 1:
        parser.error("--epochs must be positive.")
    return args


def read_dataset():
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"{MANIFEST_PATH} is missing. Run prepare.py first.")
    before = MANIFEST_PATH.read_bytes()
    samples = load_manifest()
    if MANIFEST_PATH.read_bytes() != before:
        raise RuntimeError("The manifest changed while it was being read.")
    return samples, hashlib.sha256(before).hexdigest()


def checkpoint_path(run_dir, epoch):
    return run_dir / "checkpoints" / f"epoch_{epoch:03d}.pt"


@contextmanager
def run_log(path):
    logger = logging.getLogger(f"photo_multitask.{path.stem}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    with path.open("x", encoding="utf-8") as log_file:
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
