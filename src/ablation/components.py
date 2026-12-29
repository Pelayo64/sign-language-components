"""Script to define which components of a sign are kept."""

from dataclasses import dataclass
from itertools import combinations

COMPONENTS = {"H": "handshape", "L": "location", "M": "movement"}
FULL = "HLM"
EMPTY = "none"
SHUFFLED = "HLM-shuffled"


@dataclass(frozen=True)
class Condition:
    """Components of the sign that the model is allowed to see."""

    handshape: bool = True
    location: bool = True
    movement: bool = True
    shuffle: bool = False  # keeps all the frames but destroys their order


def parse_condition(name: str) -> Condition:
    """Converts the name of a condition into the components it keeps.

    Args:
        name: Letters of the kept components ("HLM", "HL", "M"...), "none" or
            "HLM-shuffled".

    Returns:
        Condition.

    Raises:
        ValueError: If the name is unknown.
    """

    if name == SHUFFLED:
        return Condition(shuffle=True)
    if name not in factorial_conditions():
        raise ValueError(f"Unknown condition '{name}'.")
    kept = "" if name == EMPTY else name
    return Condition("H" in kept, "L" in kept, "M" in kept)


def factorial_conditions() -> list[str]:
    """Lists the 8 subsets of components, from the full sign to the empty one.

    Returns:
        Names of the conditions.
    """

    letters = tuple(COMPONENTS)
    subsets = [
        "".join(subset)
        for size in range(len(letters), 0, -1)
        for subset in combinations(letters, size)
    ]
    return [*subsets, EMPTY]


def all_conditions() -> list[str]:
    """Lists every condition of the study.

    Returns:
        The 8 subsets and the shuffled control.
    """

    return [*factorial_conditions(), SHUFFLED]
