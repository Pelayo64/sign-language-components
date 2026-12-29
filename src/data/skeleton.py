"""Script to define the skeleton and turn it into model features."""

from dataclasses import dataclass

import numpy as np

# Joints taken from the 33 MediaPipe pose landmarks: nose, shoulders, elbows, wrists
POSE_LANDMARKS = (0, 11, 12, 13, 14, 15, 16)
LEFT_SHOULDER, RIGHT_SHOULDER = 1, 2
N_BODY = len(POSE_LANDMARKS)
N_HAND = 21
N_JOINTS = N_BODY + 2 * N_HAND

BODY = slice(0, N_BODY)
LEFT_HAND = slice(N_BODY, N_BODY + N_HAND)
RIGHT_HAND = slice(N_BODY + N_HAND, N_JOINTS)
HANDS = (LEFT_HAND, RIGHT_HAND)
# Wrist and base of each finger: they barely move when the fingers do
PALM = (0, 5, 9, 13, 17)

# body + (wrist + fingers relative to the wrist) of both hands + presence of each hand
N_FEATURES = 2 * N_BODY + 2 * 2 * N_HAND + 2


@dataclass(frozen=True)
class Skeleton:
    """Clean joints of a clip.

    Attributes:
        joints: Coordinates without missing values. Dimensions: [T, N_JOINTS, 2].
        present: Whether the left and right hands were ever detected. Dimensions: [2].
    """

    joints: np.ndarray
    present: np.ndarray


def _interpolate(track: np.ndarray) -> np.ndarray:
    """Fills the missing values of a joint group linearly over time.

    Args:
        track: Coordinates with NaN in the missing frames. Dimensions: [T, J, 2].

    Returns:
        Coordinates without NaN, or zeros if the group never appears.
    """

    valid = ~np.isnan(track).any(axis=(1, 2))
    if not valid.any():
        return np.zeros_like(track)

    times = np.arange(len(track))
    flat = track.reshape(len(track), -1)
    filled = [np.interp(times, times[valid], column[valid]) for column in flat.T]
    return np.stack(filled, axis=1).reshape(track.shape).astype(track.dtype)


def clean_joints(joints: np.ndarray) -> Skeleton:
    """Fills the frames where the detector missed the body or a hand.

    Args:
        joints: Raw coordinates, with NaN when missing. Dimensions: [T, N_JOINTS, 2].

    Returns:
        Clean skeleton in the same coordinates.
    """

    groups = [_interpolate(joints[:, group]) for group in (BODY, *HANDS)]
    present = [bool((~np.isnan(joints[:, hand])).all((1, 2)).any()) for hand in HANDS]
    return Skeleton(np.concatenate(groups, axis=1), np.array(present))


def shoulder_frame(joints: np.ndarray) -> tuple[np.ndarray, float]:
    """Computes the reference frame of the signer.

    Args:
        joints: Clean coordinates. Dimensions: [T, N_JOINTS, 2].

    Returns:
        Point between the shoulders [2] and shoulder width (medians over the clip).
    """

    left, right = joints[:, LEFT_SHOULDER], joints[:, RIGHT_SHOULDER]
    center = np.median((left + right) / 2, axis=0)
    width = float(np.median(np.linalg.norm(left - right, axis=1)))
    return center, max(width, 1e-6)


def normalize(skeleton: Skeleton) -> Skeleton:
    """Expresses the joints in shoulder widths from the center of the shoulders.

    Args:
        skeleton: Skeleton in image coordinates.

    Returns:
        Skeleton that does not depend on the size or position of the signer.
    """

    center, width = shoulder_frame(skeleton.joints)
    joints = (skeleton.joints - center) / width
    for hand, present in zip(HANDS, skeleton.present):
        if not present:
            joints[:, hand] = 0.0
    return Skeleton(joints.astype(np.float32), skeleton.present)


def to_features(skeleton: Skeleton) -> np.ndarray:
    """Builds the input of the keypoint model.

    Fingers are expressed relative to their wrist, so handshape and location use
    different features.

    Args:
        skeleton: Normalized (and possibly ablated) skeleton.

    Returns:
        Features. Dimensions: [T, N_FEATURES].
    """

    n_frames = len(skeleton.joints)
    parts = [skeleton.joints[:, BODY]]
    for hand in HANDS:
        points = skeleton.joints[:, hand]
        parts += [points[:, :1], points[:, 1:] - points[:, :1]]
    coordinates = np.concatenate(parts, axis=1).reshape(n_frames, -1)
    presence = np.tile(skeleton.present.astype(np.float32), (n_frames, 1))
    return np.concatenate([coordinates, presence], axis=1).astype(np.float32)
