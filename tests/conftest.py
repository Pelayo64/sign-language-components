"""Fixtures shared by the tests: a tiny synthetic dataset."""

from itertools import product
from pathlib import Path

import pytest

from src.data.index import ClipRecord
from src.data.synthetic import generate_dataset

N_FRAMES = 8
CLIP_SIZE = 64
N_CLASSES = 4


@pytest.fixture(scope="session")
def dataset_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Creates 4 signs, 6 signers and 2 repetitions with keypoints and frames."""

    folder = tmp_path_factory.mktemp("synthetic")
    records = [
        ClipRecord(sign, signer, repetition)
        for sign, signer, repetition in product(
            range(1, N_CLASSES + 1), range(1, 7), (1, 2)
        )
    ]
    generate_dataset(folder, records, N_FRAMES, CLIP_SIZE)
    return folder
