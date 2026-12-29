"""Script to compute the metrics of the study."""

from itertools import combinations
from math import factorial

import numpy as np

from src.ablation.components import COMPONENTS, EMPTY
from src.data.index import is_outdoor


def accuracy(targets: np.ndarray, predictions: np.ndarray) -> float:
    """Computes the fraction of correct predictions.

    Args:
        targets: Real classes. Dimensions: [N].
        predictions: Predicted classes. Dimensions: [N].

    Returns:
        Accuracy.
    """

    return float((targets == predictions).mean())


def macro_f1(targets: np.ndarray, predictions: np.ndarray) -> float:
    """Computes the F1 score averaged over the classes that appear.

    Args:
        targets: Real classes. Dimensions: [N].
        predictions: Predicted classes. Dimensions: [N].

    Returns:
        Macro F1.
    """

    scores = []
    for label in np.union1d(targets, predictions):
        hits = np.sum((targets == label) & (predictions == label))
        total = np.sum(targets == label) + np.sum(predictions == label)
        scores.append(2 * hits / total)
    return float(np.mean(scores))


def cross_session_rate(targets: np.ndarray, predictions: np.ndarray) -> float:
    """Measures how often signs of different recording sessions are confused.

    Signs 1-23 were filmed outdoors and the rest indoors. A model that recognizes the
    background would almost never confuse both groups.

    Args:
        targets: Real classes. Dimensions: [N].
        predictions: Predicted classes. Dimensions: [N].

    Returns:
        Fraction of the errors that cross sessions (NaN if there are no errors).
    """

    wrong = targets != predictions
    if not wrong.any():
        return float("nan")
    crossed = is_outdoor(targets[wrong]) != is_outdoor(predictions[wrong])
    return float(np.mean(crossed))


def shapley_values(scores: dict[str, float]) -> dict[str, float]:
    """Shares the score of the full sign among its components.

    The value of a component is its marginal contribution averaged over every order
    in which components can be added. With 3 components the 8 subsets are known, so
    the result is exact and the values add up to v(HLM) - v(none).

    Args:
        scores: Score of each of the 8 conditions.

    Returns:
        Shapley value of each component letter.
    """

    letters = tuple(COMPONENTS)
    size = len(letters)

    def value(subset: set[str]) -> float:
        name = "".join(letter for letter in letters if letter in subset)
        return scores[name or EMPTY]

    result = {}
    for letter in letters:
        others = [other for other in letters if other != letter]
        total = 0.0
        for count in range(size):
            weight = factorial(count) * factorial(size - count - 1) / factorial(size)
            for subset in combinations(others, count):
                total += weight * (value({*subset, letter}) - value(set(subset)))
        result[letter] = total
    return result
