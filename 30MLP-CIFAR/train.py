from math import cos, pi
from time import monotonic

import torch
import torch.nn as nn
from torch.optim import AdamW

from cifar import BATCH_SIZE, NUM_WORKERS, load_cifar, make_loader
from evaluate import TRAIN_TARGET, evaluate
from models import LEARNING_RATES, build_model
from run import (
    RESULTS_DIR, SEED, WEIGHT_DECAY, atomic_output, load_checkpoint,
    parse_args, run_log, select_device, selected_models,
)


def learning_rate_at(epoch, epochs, warmup, base_lr):
    if epoch <= warmup:
        return base_lr * epoch / warmup
    progress = (epoch - warmup - 1) / max(1, epochs - warmup - 1)
    return base_lr * (0.05 + 0.95 * (1 + cos(pi * progress)) / 2)


def train_epoch(model, loader, optimizer, criterion, device, epoch, stop_epoch, logger):
    model.train()
    total_loss = torch.zeros((), device=device)
    samples = 0

    for step, (images, labels) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.detach() * labels.numel()
        samples += labels.numel()
        if step % 100 == 0:
            logger.info(
                "Epoch %d/%d | batch %d/%d | mean_loss=%.6f",
                epoch, stop_epoch, step, len(loader), total_loss.item() / samples,
            )

    return total_loss.item() / samples


def train(model, clean_set, optimizer, device, *, epochs, completed, resume, base_lr, logger):
    clean_epochs = epochs if resume else max(1, epochs // 6)
    warmup = min(5, epochs // 5)
    seed = SEED + completed
    clean_loader = make_loader(clean_set, device, shuffle=True, seed=seed + 1)
    augmented_loader = None
    if clean_epochs < epochs:
        augmented_set = load_cifar(train=True, augment=True)
        augmented_loader = make_loader(augmented_set, device, shuffle=True, seed=seed)

    criterion = nn.CrossEntropyLoss()
    options = {key: value for key, value in optimizer.param_groups[0].items() if key != "params"}
    logger.info(
        "Training started | optimizer=%s | options=%s | loss=%s | from_epoch=%d | "
        "epochs=%d | warmup=%d | last_clean_epochs=%d | seed=%d | batch_size=%d | num_workers=%d",
        type(optimizer).__name__, options, type(criterion).__name__, completed,
        epochs, warmup, clean_epochs, seed, BATCH_SIZE, NUM_WORKERS,
    )
    stop_epoch = completed + epochs
    start = monotonic()
    for step in range(1, epochs + 1):
        epoch = completed + step
        lr = learning_rate_at(step, epochs, warmup, base_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        augmented = step <= epochs - clean_epochs
        loader = augmented_loader if augmented else clean_loader
        loss = train_epoch(model, loader, optimizer, criterion, device, epoch, stop_epoch, logger)
        logger.info(
            "Epoch %d/%d finished | phase=%s | lr=%.8f | mean_loss=%.6f",
            epoch, stop_epoch, "augmented" if augmented else "clean", lr, loss,
        )

    return monotonic() - start


def run_training(name, args, device):
    output_dir = RESULTS_DIR / name
    checkpoint_path = output_dir / "net.pt"
    with run_log(output_dir / "train.log") as logger:
        logger.info("Run started | model=%s | device=%s | checkpoint=%s", name, device, checkpoint_path)
        checkpoint = load_checkpoint(checkpoint_path, name) if checkpoint_path.is_file() else None
        if args.resume and checkpoint is None:
            raise FileNotFoundError(f"Cannot resume without {checkpoint_path}.")

        torch.manual_seed(SEED)
        model = build_model(name, device)
        parameters = sum(parameter.numel() for parameter in model.parameters())
        logger.info("Model=%s | parameters=%d", type(model).__name__, parameters)
        clean_set = load_cifar(train=True)
        logger.info("CIFAR-10 training set | root=%s | samples=%d", clean_set.root, len(clean_set))

        completed = 0
        training_seconds = 0.0
        if checkpoint is not None:
            model.load_state_dict(checkpoint["model_state"])
            completed = checkpoint["epochs"]
            training_seconds = checkpoint["training_seconds"]

        should_train = checkpoint is None or args.resume
        if should_train:
            base_lr = LEARNING_RATES[name] * (0.25 if args.resume else 1.0)
            optimizer = AdamW(model.parameters(), lr=base_lr, weight_decay=WEIGHT_DECAY)
            if args.resume:
                optimizer.load_state_dict(checkpoint["optimizer_state"])
                optimizer.param_groups[0]["lr"] = base_lr
                torch.manual_seed(SEED + completed)

            training_seconds += train(
                model, clean_set, optimizer, device, epochs=args.epochs,
                completed=completed, resume=args.resume, base_lr=base_lr, logger=logger,
            )
            completed += args.epochs
        else:
            logger.info("Evaluating existing checkpoint | epochs=%d", completed)

        logger.info("Evaluating the full CIFAR-10 training set without augmentation")
        accuracy = evaluate(model, make_loader(clean_set, device), device, report=logger.info)
        if should_train:
            state = {
                "model": name,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "epochs": completed,
                "parameters": parameters,
                "training_seconds": training_seconds,
                "train_samples": len(clean_set),
                "train_accuracy": accuracy,
            }
            with atomic_output(checkpoint_path, binary=True) as output:
                torch.save(state, output)
            logger.info("Checkpoint saved | path=%s | training_seconds=%.2f", checkpoint_path, training_seconds)

        passed = accuracy > TRAIN_TARGET
        logger.info("Training accuracy gate | accuracy=%.4f%% | required > %.0f%% | passed=%s",
                    accuracy * 100, TRAIN_TARGET * 100, passed)
        return passed


def main():
    args = parse_args(training=True)
    device = select_device()
    failures = [
        name for name in selected_models(args.model) if not run_training(name, args, device)
    ]
    if failures:
        raise SystemExit("Training accuracy must be greater than 90% for: " + ", ".join(failures))


if __name__ == "__main__":
    main()
