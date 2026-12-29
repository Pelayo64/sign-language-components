"""Script to index the videos and split them by signer."""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FILENAME_PATTERN = re.compile(r"^(\d{3})_(\d{3})_(\d{3})$")
# Signs 1-23 were recorded outdoors and signs 24-64 indoors (Ronchetti et al., 2016)
LAST_OUTDOOR_SIGN = 23


@dataclass(frozen=True, order=True)
class ClipRecord:
    """Identity of one video, using the numbering of LSA64 (starting at 1)."""

    sign: int
    signer: int
    repetition: int

    @property
    def stem(self) -> str:
        """Name of the video without extension."""

        return f"{self.sign:03d}_{self.signer:03d}_{self.repetition:03d}"

    @property
    def label(self) -> int:
        """Class index starting at 0."""

        return self.sign - 1

    @property
    def seed(self) -> int:
        """Integer that identifies the clip, used to make shuffling repeatable."""

        return self.sign * 1_000_000 + self.signer * 1_000 + self.repetition


def parse_stem(stem: str) -> ClipRecord:
    """Reads the sign, signer and repetition from a file name.

    Args:
        stem: File name without extension, such as "012_003_005".

    Returns:
        Record of the clip.

    Raises:
        ValueError: If the name does not follow the LSA64 convention.
    """

    match = FILENAME_PATTERN.match(stem)
    if match is None:
        raise ValueError(f"'{stem}' does not follow the SIGN_SIGNER_REPETITION format.")
    sign, signer, repetition = (int(group) for group in match.groups())
    return ClipRecord(sign, signer, repetition)


def find_clips(folder: str | Path, suffix: str) -> list[ClipRecord]:
    """Lists the clips stored in a folder.

    Args:
        folder: Folder to inspect (subfolders are included).
        suffix: Extension of the files, such as ".mp4".

    Returns:
        Sorted records.

    Raises:
        FileNotFoundError: If there are no clips in the folder.
    """

    records = sorted(parse_stem(path.stem) for path in Path(folder).rglob(f"*{suffix}"))
    if not records:
        raise FileNotFoundError(f"No {suffix} clips found in '{folder}'.")
    return records


def signer_folds(n_signers: int, n_folds: int) -> list[dict[str, set[int]]]:
    """Builds signer-independent folds.

    Every signer is tested exactly once. The validation signers of a fold are the
    test signers of the next one.

    Args:
        n_signers: Number of signers, numbered from 1.
        n_folds: Number of folds.

    Returns:
        List with the "train", "val" and "test" signers of each fold.

    Raises:
        ValueError: If signers cannot be divided equally or there are too few folds.
    """

    if n_folds < 3 or n_signers % n_folds != 0:
        raise ValueError("Use at least 3 folds and a number that divides the signers.")

    size = n_signers // n_folds
    groups = [
        set(range(fold * size + 1, (fold + 1) * size + 1)) for fold in range(n_folds)
    ]
    everyone = set(range(1, n_signers + 1))
    folds = []
    for fold, test in enumerate(groups):
        val = groups[(fold + 1) % n_folds]
        folds.append({"train": everyone - test - val, "val": val, "test": test})
    return folds


def split_records(
    records: list[ClipRecord], signers: dict[str, set[int]]
) -> dict[str, list[ClipRecord]]:
    """Distributes the clips according to their signer.

    Args:
        records: All the clips.
        signers: Signers of each split.

    Returns:
        Clips of each split.
    """

    return {
        split: [record for record in records if record.signer in members]
        for split, members in signers.items()
    }


def is_outdoor(label: np.ndarray) -> np.ndarray:
    """Tells which classes belong to the outdoor recording session.

    Args:
        label: Class indices starting at 0. Dimensions: [N].

    Returns:
        True for the signs recorded outdoors. Dimensions: [N].
    """

    return label + 1 <= LAST_OUTDOOR_SIGN
