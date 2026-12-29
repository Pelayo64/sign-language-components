"""Tests that check that every ablation removes its component and nothing else."""

from pathlib import Path

import numpy as np
import pytest

from src.ablation.components import (
    all_conditions,
    factorial_conditions,
    parse_condition,
)
from src.ablation.keypoints import ablate_keypoints
from src.ablation.video import ablate_video
from src.config import VideoAblationConfig
from src.data.datasets import load_skeleton
from src.data.index import ClipRecord
from src.data.skeleton import BODY, HANDS, Skeleton, normalize

SETTINGS = VideoAblationConfig()
RECORD = ClipRecord(1, 1, 1)


@pytest.fixture
def skeleton(dataset_dir: Path) -> Skeleton:
    """Loads a normalized skeleton."""

    return normalize(load_skeleton(dataset_dir, RECORD))


def _fingers(joints: np.ndarray, hand: slice) -> np.ndarray:
    """Expresses the fingers relative to their wrist."""

    return joints[:, hand] - joints[:, hand][:, :1]


def test_conditions() -> None:
    """Checks the names of the 8 subsets and the shuffled control."""

    names = factorial_conditions()
    assert names == ["HLM", "HL", "HM", "LM", "H", "L", "M", "none"]
    assert len({parse_condition(name) for name in all_conditions()}) == 9
    with pytest.raises(ValueError):
        parse_condition("MLH")


def test_full_condition_changes_nothing(skeleton: Skeleton) -> None:
    """Checks that the complete sign is untouched."""

    result = ablate_keypoints(skeleton, parse_condition("HLM"), 0)
    np.testing.assert_array_equal(result.joints, skeleton.joints)


def test_removing_handshape_keeps_the_wrists(skeleton: Skeleton) -> None:
    """Checks that fingers disappear but location and movement remain."""

    result = ablate_keypoints(skeleton, parse_condition("LM"), 0).joints
    np.testing.assert_array_equal(result[:, BODY], skeleton.joints[:, BODY])
    for hand in HANDS:
        assert not _fingers(result, hand).any()
        wrist = skeleton.joints[:, hand][:, 0]
        np.testing.assert_array_equal(result[:, hand][:, 0], wrist)


def test_removing_location_keeps_shape_and_path(skeleton: Skeleton) -> None:
    """Checks that only the average position and the body are lost."""

    result = ablate_keypoints(skeleton, parse_condition("HM"), 0).joints
    assert not result[:, BODY].any()
    for hand in HANDS:
        np.testing.assert_allclose(
            _fingers(result, hand), _fingers(skeleton.joints, hand), atol=1e-5
        )
        path = np.diff(skeleton.joints[:, hand][:, 0], axis=0)
        np.testing.assert_allclose(
            np.diff(result[:, hand][:, 0], axis=0), path, atol=1e-5
        )
        np.testing.assert_allclose(result[:, hand][:, 0].mean(axis=0), 0, atol=1e-5)


def test_removing_location_hides_a_translation(skeleton: Skeleton) -> None:
    """Checks that the same sign made elsewhere gives the same input."""

    moved = skeleton.joints.copy()
    moved[:, HANDS[1]] += np.array([0.4, -0.7], dtype=np.float32)
    condition = parse_condition("HM")
    original = ablate_keypoints(skeleton, condition, 0).joints
    result = ablate_keypoints(Skeleton(moved, skeleton.present), condition, 0).joints
    np.testing.assert_allclose(original, result, atol=1e-5)


def test_removing_movement_repeats_the_middle_frame(skeleton: Skeleton) -> None:
    """Checks that all the frames are the middle one."""

    result = ablate_keypoints(skeleton, parse_condition("HL"), 0).joints
    assert (result == skeleton.joints[len(result) // 2]).all()


def test_shuffling_is_repeatable_and_keeps_the_frames(skeleton: Skeleton) -> None:
    """Checks that shuffling only changes the order."""

    condition = parse_condition("HLM-shuffled")
    first = ablate_keypoints(skeleton, condition, 7).joints
    second = ablate_keypoints(skeleton, condition, 7).joints
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, skeleton.joints)
    np.testing.assert_allclose(np.sort(first, axis=0), np.sort(skeleton.joints, axis=0))


@pytest.fixture
def clip(dataset_dir: Path) -> tuple[np.ndarray, Skeleton]:
    """Loads the frames and the skeleton of a clip."""

    frames = np.load(dataset_dir / f"{RECORD.stem}_frames.npy")
    return frames, load_skeleton(dataset_dir, RECORD)


@pytest.mark.parametrize("name", all_conditions())
def test_video_keeps_shape_and_input(
    clip: tuple[np.ndarray, Skeleton], name: str
) -> None:
    """Checks the output format and that the original frames are not modified."""

    frames, skeleton = clip
    original = frames.copy()
    result = ablate_video(frames, skeleton, parse_condition(name), 0, SETTINGS)
    assert result.shape == frames.shape
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(frames, original)


def test_video_without_handshape_hides_the_fingers(
    clip: tuple[np.ndarray, Skeleton],
) -> None:
    """Checks that no green pixel (the drawn hand) remains visible."""

    frames, skeleton = clip
    result = ablate_video(frames, skeleton, parse_condition("LM"), 0, SETTINGS)
    green = (frames[..., 1] > 120) & (frames[..., 0] < 60)
    remaining = (result[..., 1] > 120) & (result[..., 0] < 60)
    assert green.any()
    assert not remaining.any()


def test_video_without_location_removes_the_background(
    clip: tuple[np.ndarray, Skeleton],
) -> None:
    """Checks that only the area of the hand is not black."""

    frames, skeleton = clip
    result = ablate_video(frames, skeleton, parse_condition("HM"), 0, SETTINGS)
    visible = result.any(axis=-1).mean()
    assert 0 < visible < 0.3


def test_video_empty_condition_is_the_same_for_every_sign(dataset_dir: Path) -> None:
    """Checks that no information about the sign remains."""

    results = []
    for sign in (1, 2, 3, 4):
        record = ClipRecord(sign, 1, 1)
        frames = np.load(dataset_dir / f"{record.stem}_frames.npy")
        skeleton = load_skeleton(dataset_dir, record)
        results.append(
            ablate_video(frames, skeleton, parse_condition("none"), 0, SETTINGS)
        )
    for result in results[1:]:
        assert (result != results[0]).mean() < 0.02
