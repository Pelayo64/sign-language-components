"""Script to remove components of a sign from its keypoints."""

import numpy as np

from src.ablation.components import Condition
from src.data.skeleton import BODY, HANDS, Skeleton


def frame_order(n_frames: int, condition: Condition, seed: int) -> np.ndarray:
    """Chooses which frames are shown and in which order.

    Args:
        n_frames: Number of frames of the clip.
        condition: Components to keep.
        seed: Seed of the clip, so that its shuffled order never changes.

    Returns:
        Frame indices. Dimensions: [n_frames].
    """

    if not condition.movement:
        return np.full(n_frames, n_frames // 2)
    if condition.shuffle:
        return np.random.default_rng(seed).permutation(n_frames)
    return np.arange(n_frames)


def ablate_keypoints(skeleton: Skeleton, condition: Condition, seed: int) -> Skeleton:
    """Removes from the keypoints the components that are not in the condition.

    - Movement: every frame is replaced by the middle one.
    - Location: the body is erased and the path of each hand is centered at the
      origin, so its shape and trajectory remain but not where it was signed.
    - Handshape: the finger joints collapse onto the wrist.

    Args:
        skeleton: Normalized skeleton.
        condition: Components to keep.
        seed: Seed of the clip.

    Returns:
        New skeleton with the same dimensions.
    """

    order = frame_order(len(skeleton.joints), condition, seed)
    joints = skeleton.joints[order].copy()

    if not condition.location:
        joints[:, BODY] = 0.0
        for hand in HANDS:
            joints[:, hand] -= joints[:, hand][:, :1].mean(axis=0, keepdims=True)
    if not condition.handshape:
        for hand in HANDS:
            joints[:, hand] = joints[:, hand][:, :1]

    return Skeleton(joints, skeleton.present)
