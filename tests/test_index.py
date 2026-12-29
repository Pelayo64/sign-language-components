"""Tests of the index of the dataset and the signer-independent folds."""

from pathlib import Path

import numpy as np
import pytest

from src.data.index import (
    ClipRecord,
    find_clips,
    is_outdoor,
    parse_stem,
    signer_folds,
    split_records,
)


def test_parse_stem_round_trip() -> None:
    """Checks that the name of a clip is read and rebuilt."""

    record = parse_stem("012_003_005")
    assert record == ClipRecord(sign=12, signer=3, repetition=5)
    assert record.stem == "012_003_005"
    assert record.label == 11


@pytest.mark.parametrize("stem", ["12_3_5", "012_003", "video", "012_003_005_frames"])
def test_parse_stem_rejects_other_names(stem: str) -> None:
    """Checks that unexpected files are not silently accepted."""

    with pytest.raises(ValueError):
        parse_stem(stem)


def test_find_clips_empty_folder(tmp_path: Path) -> None:
    """Checks the error when the dataset is missing."""

    with pytest.raises(FileNotFoundError):
        find_clips(tmp_path, ".mp4")


def test_folds_never_share_signers() -> None:
    """Checks that splits are disjoint and every signer is tested once."""

    folds = signer_folds(10, 5)
    for fold in folds:
        assert not fold["train"] & fold["val"]
        assert not fold["train"] & fold["test"]
        assert not fold["val"] & fold["test"]
        assert set.union(*fold.values()) == set(range(1, 11))
    assert sorted(signer for fold in folds for signer in fold["test"]) == list(
        range(1, 11)
    )


@pytest.mark.parametrize("sizes", [(10, 2), (10, 4)])
def test_folds_reject_invalid_sizes(sizes: tuple[int, int]) -> None:
    """Checks the validation of the number of folds."""

    with pytest.raises(ValueError):
        signer_folds(*sizes)


def test_split_records_keeps_every_clip() -> None:
    """Checks that clips follow their signer."""

    records = [ClipRecord(1, signer, 1) for signer in range(1, 11)]
    splits = split_records(records, signer_folds(10, 5)[0])
    assert {record.signer for record in splits["test"]} == {1, 2}
    assert sum(len(split) for split in splits.values()) == len(records)


def test_is_outdoor_boundary() -> None:
    """Checks the last outdoor sign (23) and the first indoor one (24)."""

    assert is_outdoor(np.array([22, 23])).tolist() == [True, False]
