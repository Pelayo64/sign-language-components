"""Script to write the tables and figures of the study."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.ablation.components import COMPONENTS, all_conditions
from src.analysis.runs import (
    RETRAIN,
    TEST_ONLY,
    Metrics,
    fold_scores,
    fold_shapley,
    load_runs,
)
from src.models.factory import MODALITIES

COLORS = {"pose": "#257de0", "video": "#f47230"}
INK, GRID = "#666666", "#efefef"
Scores = dict[tuple[str, str, str], dict[int, Metrics]]


def _mean_std(values: list[float]) -> tuple[float, float]:
    """Computes the mean and the sample standard deviation.

    Args:
        values: Values of the folds.

    Returns:
        Mean and standard deviation (NaN with a single fold).
    """

    deviation = np.std(values, ddof=1) if len(values) > 1 else float("nan")
    return float(np.mean(values)), float(deviation)


def write_tables(scores: Scores, folder: Path) -> None:
    """Writes the metrics and the Shapley values as CSV files.

    Args:
        scores: Metrics of each fold.
        folder: Output folder.
    """

    with open(folder / "summary.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        names = ("accuracy", "macro_f1", "cross_session")
        header = [f"{name}_{stat}" for name in names for stat in ("mean", "std")]
        writer.writerow(["modality", "protocol", "condition", "n_folds", *header])
        for key, folds in sorted(scores.items()):
            cells = [
                f"{value:.4f}"
                for name in names
                for value in _mean_std([fold[name] for fold in folds.values()])
            ]
            writer.writerow([*key, len(folds), *cells])

    with open(folder / "shapley.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["modality", "protocol", "component", "n_folds", "value_mean", "value_std"]
        )
        for modality in MODALITIES:
            for protocol in (RETRAIN, TEST_ONLY):
                values = fold_shapley(scores, modality, protocol)
                for letter, name in COMPONENTS.items():
                    if values:
                        mean, std = _mean_std([fold[letter] for fold in values])
                        row = [modality, protocol, name, len(values)]
                        writer.writerow([*row, f"{mean:.4f}", f"{std:.4f}"])


def _plot_groups(
    groups: dict[str, dict[str, list[float]]],
    categories: list[str],
    labels: tuple[str, str],
    path: Path,
) -> None:
    """Draws grouped bars with the mean, the deviation and the value of each fold.

    Args:
        groups: Values of each fold for every modality and category.
        categories: Order of the categories.
        labels: Title and label of the vertical axis.
        path: Path of the figure.
    """

    figure, axis = plt.subplots(figsize=(9, 4.5))
    width = 0.8 / len(groups)
    for index, (modality, values) in enumerate(groups.items()):
        shown = [name for name in categories if name in values]
        center = np.array([categories.index(name) for name in shown])
        center = center + (index - (len(groups) - 1) / 2) * width
        stats = np.array([_mean_std(values[name]) for name in shown])
        axis.bar(
            center, stats[:, 0], width * 0.94, color=COLORS[modality], label=modality
        )
        errors = np.nan_to_num(stats[:, 1])
        axis.errorbar(center, stats[:, 0], errors, fmt="none", ecolor=INK, capsize=3)
        for position, name in zip(center, shown):
            folds = values[name]
            axis.scatter([position] * len(folds), folds, s=10, color=INK, zorder=3)

    axis.set_title(labels[0], loc="left")
    axis.set_ylabel(labels[1])
    axis.set_xticks(range(len(categories)), categories)
    axis.grid(axis="y", color=GRID)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    if len(groups) > 1:
        axis.legend(title="Input", frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def plot_accuracy(scores: Scores, protocol: str, path: Path) -> None:
    """Draws the accuracy of every condition.

    Args:
        scores: Metrics of each fold.
        protocol: Either "retrain" or "test-only".
        path: Path of the figure.
    """

    groups: dict[str, dict[str, list[float]]] = {}
    for modality in MODALITIES:
        values = {
            name: [fold["accuracy"] for fold in folds.values()]
            for name in all_conditions()
            if (folds := scores.get((modality, protocol, name)))
        }
        if values:
            groups[modality] = values
    if groups:
        title = f"Accuracy when only some components are kept ({protocol})"
        label = "Accuracy on unseen signers"
        _plot_groups(groups, all_conditions(), (title, label), path)


def plot_shapley(scores: Scores, protocol: str, path: Path) -> None:
    """Draws the contribution of every component.

    Args:
        scores: Metrics of each fold.
        protocol: Either "retrain" or "test-only".
        path: Path of the figure.
    """

    groups = {}
    for modality in MODALITIES:
        folds = fold_shapley(scores, modality, protocol)
        if folds:
            groups[modality] = {
                name: [fold[letter] for fold in folds]
                for letter, name in COMPONENTS.items()
            }
    if groups:
        title = f"Contribution of each component ({protocol})"
        labels = (title, "Shapley value (accuracy)")
        _plot_groups(groups, list(COMPONENTS.values()), labels, path)


def write_report(results_dir: Path, figures_dir: Path) -> None:
    """Creates every table and figure from the saved runs.

    Args:
        results_dir: Folder with the runs, where the tables are also written.
        figures_dir: Folder of the figures.
    """

    figures_dir.mkdir(parents=True, exist_ok=True)
    scores = fold_scores(load_runs(results_dir))
    write_tables(scores, results_dir)
    for protocol in (RETRAIN, TEST_ONLY):
        plot_accuracy(scores, protocol, figures_dir / f"accuracy_{protocol}.png")
        plot_shapley(scores, protocol, figures_dir / f"shapley_{protocol}.png")


def plot_training(history: dict[str, list[float]], path: Path) -> None:
    """Draws the evolution of the loss and the accuracy.

    Args:
        history: Metrics of each epoch.
        path: Path of the figure.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, metric in zip(axes, ("loss", "acc")):
        for split, color in (("train", COLORS["pose"]), ("val", COLORS["video"])):
            values = history[f"{split}_{metric}"]
            axis.plot(range(1, len(values) + 1), values, color=color, label=split)
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Loss" if metric == "loss" else "Accuracy")
        axis.grid(color=GRID)
        axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_preview(clips: dict[str, np.ndarray], path: Path, n_columns: int = 5) -> None:
    """Shows some frames of a clip under every condition.

    Args:
        clips: RGB frames [T, S, S, 3] of each condition.
        path: Path of the figure.
        n_columns: Number of frames to show.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(
        len(clips), n_columns, figsize=(1.6 * n_columns, 1.6 * len(clips))
    )
    for row, (name, frames) in zip(axes, clips.items()):
        chosen = np.linspace(0, len(frames) - 1, n_columns).round().astype(int)
        for axis, index in zip(row, chosen):
            axis.imshow(frames[index])
            axis.set_xticks([])
            axis.set_yticks([])
        row[0].set_ylabel(name)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)
