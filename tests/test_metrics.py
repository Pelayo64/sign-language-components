"""Tests of the metrics, the stored runs and the report."""

from pathlib import Path

import numpy as np
import pytest

from src.ablation.components import EMPTY, factorial_conditions
from src.analysis.metrics import (
    accuracy,
    cross_session_rate,
    macro_f1,
    shapley_values,
)
from src.analysis.report import write_report
from src.analysis.runs import RETRAIN, Run, fold_scores, load_runs, save_run


def test_accuracy_and_f1() -> None:
    """Checks a case solved by hand."""

    targets, predictions = np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1])
    assert accuracy(targets, predictions) == 0.75
    assert macro_f1(targets, predictions) == pytest.approx((2 / 3 + 4 / 5) / 2)


def test_cross_session_rate() -> None:
    """Checks that only the errors between sessions count."""

    targets, predictions = np.array([0, 0, 0, 40]), np.array([0, 1, 40, 41])
    assert cross_session_rate(targets, predictions) == pytest.approx(1 / 3)
    assert np.isnan(cross_session_rate(targets, targets))


def test_shapley_of_an_additive_game() -> None:
    """Checks that without interactions each component gets its own weight."""

    weights = {"H": 0.5, "L": 0.3, "M": 0.1}
    scores = {
        name: 0.05 + sum(weights.get(letter, 0) for letter in name if name != EMPTY)
        for name in factorial_conditions()
    }
    assert shapley_values(scores) == pytest.approx(weights)


def test_shapley_adds_up_to_the_total_gain() -> None:
    """Checks the efficiency property with arbitrary scores."""

    values = np.random.default_rng(0).random(8)
    scores = dict(zip(factorial_conditions(), values))
    total = sum(shapley_values(scores).values())
    assert total == pytest.approx(scores["HLM"] - scores[EMPTY])


def test_seeds_are_averaged_inside_each_fold() -> None:
    """Checks that two seeds of a fold count as one observation."""

    runs = [
        Run("pose", RETRAIN, "HLM", 0, 0, [0, 1], [0, 1]),
        Run("pose", RETRAIN, "HLM", 0, 1, [0, 1], [0, 0]),
    ]
    scores = fold_scores(runs)[("pose", RETRAIN, "HLM")]
    assert list(scores) == [0]
    assert scores[0]["accuracy"] == 0.75


def test_report_from_saved_runs(tmp_path: Path) -> None:
    """Checks that tables and figures are written, even with missing conditions."""

    for fold in range(2):
        for name in factorial_conditions():
            save_run(Run("pose", RETRAIN, name, fold, 0, [0, 1], [0, fold]), tmp_path)
    save_run(Run("video", RETRAIN, "HLM", 0, 0, [0, 1], [0, 1]), tmp_path)
    assert len(load_runs(tmp_path)) == 17

    write_report(tmp_path, tmp_path / "figures")
    assert (tmp_path / "summary.csv").exists()
    shapley = (tmp_path / "shapley.csv").read_text(encoding="utf-8")
    assert "handshape" in shapley
    assert "video" not in shapley
    assert (tmp_path / "figures" / "accuracy_retrain.png").exists()
    assert (tmp_path / "figures" / "shapley_retrain.png").exists()


def test_report_without_runs(tmp_path: Path) -> None:
    """Checks the error when nothing has been run."""

    with pytest.raises(FileNotFoundError):
        load_runs(tmp_path)
