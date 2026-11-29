import argparse
import logging
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"
BATCH_SIZE = 128
NUM_WORKERS = 4
EPOCHS = 10
SEED = 42
LEARNING_RATE = 0.001
SGD_MOMENTUM = 0.9


@dataclass(frozen=True)
class Experiment:
    name: str
    optimizer: str
    initialization: str
    activation: str

    @property
    def directory(self):
        return RESULTS_DIR / self.name

    def settings(self):
        return {
            "name": self.name,
            "optimizer": self.optimizer,
            "learning_rate": LEARNING_RATE,
            "initialization": self.initialization,
            "activation": self.activation,
            "momentum": SGD_MOMENTUM if self.optimizer == "SGD" else None,
            "epochs": EPOCHS,
            "seed": SEED,
            "batch_size": BATCH_SIZE,
            "num_workers": NUM_WORKERS,
        }


EXPERIMENTS = (
    Experiment("adam_kaiming_relu", "Adam", "kaiming_uniform", "relu"),
    Experiment("sgd_kaiming_relu", "SGD", "kaiming_uniform", "relu"),
    Experiment("adam_xavier_relu", "Adam", "xavier_uniform", "relu"),
    Experiment("adam_kaiming_gelu", "Adam", "kaiming_uniform", "gelu"),
)


def select_experiments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--run",
        choices=("all", *(experiment.name for experiment in EXPERIMENTS)),
        default="all",
        help="Experiment to run (default: all).",
    )
    selection = parser.parse_args().run
    return [experiment for experiment in EXPERIMENTS if selection in ("all", experiment.name)]


def verify_settings(experiment, record):
    if record["settings"] != experiment.settings():
        raise ValueError(f"Stored settings do not match experiment {experiment.name}.")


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
