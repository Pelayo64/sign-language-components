"""Script to store the result of every experiment and combine them."""

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from src.ablation.components import factorial_conditions
from src.analysis.metrics import (
    accuracy,
    cross_session_rate,
    macro_f1,
    shapley_values,
)

RETRAIN = "retrain"  # trained and tested on the same condition (as in ROAR)
TEST_ONLY = "test-only"  # trained on the full sign and tested on the condition


@dataclass(frozen=True)
class Run:
    """Test predictions of one experiment."""

    modality: str
    protocol: str
    condition: str
    fold: int
    seed: int
    targets: list[int]
    predictions: list[int]

    @property
    def filename(self) -> str:
        """Name of the file that stores the run."""

        return run_filename(
            self.modality, self.protocol, self.condition, self.fold, self.seed
        )


def run_filename(
    modality: str, protocol: str, condition: str, fold: int, seed: int
) -> str:
    """Builds the name of the file of a run.

    Args:
        modality: Either "pose" or "video".
        protocol: Either "retrain" or "test-only".
        condition: Name of the condition.
        fold: Index of the fold.
        seed: Seed of the experiment.

    Returns:
        File name.
    """

    return f"{modality}_{protocol}_{condition}_fold{fold}_seed{seed}.json"


def save_run(run: Run, folder: Path) -> None:
    """Saves a run as JSON.

    Args:
        run: Run to save.
        folder: Output folder.
    """

    folder.mkdir(parents=True, exist_ok=True)
    (folder / run.filename).write_text(json.dumps(asdict(run)), encoding="utf-8")


def load_runs(folder: Path) -> list[Run]:
    """Reads all the runs of a folder.

    Args:
        folder: Folder with the JSON files.

    Returns:
        Runs.

    Raises:
        FileNotFoundError: If there are no runs.
    """

    paths = sorted(folder.glob("*_fold*_seed*.json"))
    if not paths:
        raise FileNotFoundError(f"There are no runs in '{folder}'.")
    return [Run(**json.loads(path.read_text(encoding="utf-8"))) for path in paths]


Metrics = dict[str, float]


def fold_scores(runs: list[Run]) -> dict[tuple[str, str, str], dict[int, Metrics]]:
    """Averages the seeds of every fold.

    Folds have different signers, so they are the unit used to measure variability.

    Args:
        runs: Runs of any modality, protocol and condition.

    Returns:
        Metrics of each fold for every (modality, protocol, condition).
    """

    grouped: dict[tuple[str, str, str], dict[int, list[Metrics]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for run in runs:
        targets, predictions = np.array(run.targets), np.array(run.predictions)
        metrics = {
            "accuracy": accuracy(targets, predictions),
            "macro_f1": macro_f1(targets, predictions),
            "cross_session": cross_session_rate(targets, predictions),
        }
        grouped[(run.modality, run.protocol, run.condition)][run.fold].append(metrics)

    return {
        key: {
            fold: {
                name: float(np.mean([seed[name] for seed in seeds]))
                for name in seeds[0]
            }
            for fold, seeds in folds.items()
        }
        for key, folds in grouped.items()
    }


def fold_shapley(
    scores: dict[tuple[str, str, str], dict[int, Metrics]],
    modality: str,
    protocol: str,
) -> list[dict[str, float]]:
    """Computes the Shapley values of every fold where the 8 conditions exist.

    Args:
        scores: Output of `fold_scores`.
        modality: Either "pose" or "video".
        protocol: Either "retrain" or "test-only".

    Returns:
        Shapley values of the accuracy, one dictionary per complete fold.
    """

    conditions = [
        scores.get((modality, protocol, name), {}) for name in factorial_conditions()
    ]
    complete = set.intersection(*(set(folds) for folds in conditions))
    return [
        shapley_values(
            {
                name: folds[fold]["accuracy"]
                for name, folds in zip(factorial_conditions(), conditions)
            }
        )
        for fold in sorted(complete)
    ]
