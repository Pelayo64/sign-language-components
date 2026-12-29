"""Tests of the cleaning and normalization of the skeleton."""

import numpy as np

from src.data.skeleton import (
    LEFT_HAND,
    N_FEATURES,
    N_JOINTS,
    RIGHT_HAND,
    clean_joints,
    normalize,
    to_features,
)


def _joints(n_frames: int = 5) -> np.ndarray:
    """Creates random joints."""

    return np.random.default_rng(0).random((n_frames, N_JOINTS, 2)).astype(np.float32)


def test_missing_frames_are_interpolated() -> None:
    """Checks that a lost hand is placed between its neighbours."""

    joints = _joints()
    joints[2, RIGHT_HAND] = np.nan
    clean = clean_joints(joints)
    expected = (joints[1, RIGHT_HAND] + joints[3, RIGHT_HAND]) / 2
    np.testing.assert_allclose(clean.joints[2, RIGHT_HAND], expected, rtol=1e-5)
    assert clean.present.tolist() == [True, True]


def test_hand_never_detected() -> None:
    """Checks that an absent hand is marked and has no coordinates."""

    joints = _joints()
    joints[:, LEFT_HAND] = np.nan
    skeleton = normalize(clean_joints(joints))
    assert skeleton.present.tolist() == [False, True]
    assert not skeleton.joints[:, LEFT_HAND].any()


def test_nothing_detected_gives_finite_features() -> None:
    """Checks the worst case: a clip without any detection."""

    skeleton = normalize(clean_joints(np.full((5, N_JOINTS, 2), np.nan)))
    assert np.isfinite(to_features(skeleton)).all()


def test_normalization_ignores_signer_size_and_position() -> None:
    """Checks the invariance to scale and translation."""

    joints = _joints()
    original = normalize(clean_joints(joints)).joints
    moved = normalize(clean_joints(joints * 1.7 + 0.3)).joints
    np.testing.assert_allclose(original, moved, atol=1e-3)


def test_features_shape() -> None:
    """Checks the dimensions of the input of the model."""

    features = to_features(normalize(clean_joints(_joints())))
    assert features.shape == (5, N_FEATURES)
    assert features.dtype == np.float32
