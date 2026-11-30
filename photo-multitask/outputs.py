from pathlib import Path, PurePosixPath

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from PIL import Image, ImageOps


_CLASS_NAMES = ("Hands down", "One hand up", "Both hands up")
_CURVES = (
    ("train", "Train", "#176491"),
    ("val", "Validation", "#986318"),
    ("test", "Test", "#8b3c73"),
)


def _write_curve(history, epochs, output_path, metric, title, ylabel, *, scale=1):
    figure = Figure(figsize=(8.5, 4.8), constrained_layout=True)
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    for split, label, color in _CURVES:
        values = [float(row[f"{split}_{metric}"]) * scale for row in history]
        axis.plot(
            epochs, values, label=label, color=color, linestyle="-", linewidth=2,
            marker="o" if len(epochs) == 1 else None,
        )

    axis.set(title=title, xlabel="Epoch", ylabel=ylabel, ylim=(0, 100 if scale == 100 else None))
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    figure.savefig(output_path, dpi=160)


def write_curves(history, output_dir):
    """保存训练、验证和测试划分的准确率与距离 MAE 曲线。"""
    history = list(history)
    epochs = [int(row["epoch"]) for row in history]
    if not epochs or epochs != sorted(set(epochs)):
        raise ValueError("Expected one row per epoch in increasing order.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    accuracy = output_dir / "accuracy.png"
    distance_mae = output_dir / "distance_mae.png"
    _write_curve(history, epochs, accuracy, "accuracy", "Gesture classification", "Accuracy (%)", scale=100)
    _write_curve(history, epochs, distance_mae, "mae_cm", "Distance regression", "Mean absolute error (cm)")
    return accuracy, distance_mae


def _select_examples(predictions, seen_distances):
    rows = sorted(predictions, key=lambda row: row["path"])
    if not rows:
        raise ValueError("Example selection requires test predictions.")
    seen_distances = set(seen_distances)
    examples = {}

    def include(row, reason):
        if row is None:
            return
        entry = examples.setdefault(row["path"], dict(row, selection_reasons=[]))
        entry["selection_reasons"].append(reason)

    for class_id in range(len(_CLASS_NAMES)):
        for is_seen, reason in ((True, "Seen distance"), (False, "New distance")):
            example = next(
                (row for row in rows
                 if row["true_class"] == class_id and (row["target_cm"] in seen_distances) == is_seen),
                None,
            )
            include(example, reason)

    include(max(rows, key=lambda row: row["absolute_error_cm"]), "Largest distance error")
    first_error = next((row for row in rows if row["true_class"] != row["predicted_class"]), None)
    include(first_error, "Classification error")
    return list(examples.values())


def _read_photo(data_dir, relative):
    name = PurePosixPath(relative)
    if name.is_absolute() or ".." in name.parts:
        raise ValueError(f"Example photo must be inside the data directory, got {relative!r}.")
    path = (data_dir / name).resolve(strict=True)
    if not path.is_relative_to(data_dir):
        raise ValueError(f"Example photo must be inside the data directory, got {relative!r}.")
    with Image.open(path) as image:
        display = ImageOps.exif_transpose(image).convert("RGB")
        display.thumbnail((512, 512), Image.Resampling.LANCZOS)
    return display


def write_examples(predictions, seen_distances, data_dir, output_dir):
    """保存测试样例拼图并返回选中的预测行及选择原因。"""
    examples = _select_examples(predictions, seen_distances)
    data_dir = Path(data_dir).resolve(strict=True)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    columns = min(3, len(examples))
    rows = (len(examples) + columns - 1) // columns
    figure = Figure(figsize=(4.3 * columns, 3.7 * rows), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.subplots(rows, columns, squeeze=False).flat
    for index, axis in enumerate(axes):
        axis.set_axis_off()
        if index >= len(examples):
            continue

        example = examples[index]
        axis.imshow(_read_photo(data_dir, example["path"]))
        true_name = _CLASS_NAMES[example["true_class"]]
        predicted_name = _CLASS_NAMES[example["predicted_class"]]
        reasons = " / ".join(example["selection_reasons"])
        axis.set_title(
            f"{reasons}\n"
            f"True {true_name}  |  Predicted {predicted_name}\n"
            f"Measured {example['target_cm']:.1f} cm  |  Predicted {example['predicted_cm']:.1f} cm\n"
            f"Absolute error {example['absolute_error_cm']:.1f} cm",
            fontsize=9,
            loc="left",
        )

    figure.savefig(output_dir / "examples.png", dpi=160)
    return examples
