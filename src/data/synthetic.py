"""Script to generate artificial signs whose components are known.

Each of the 64 classes is one combination of 4 handshapes, 4 locations and 4
movements. If the ablations are correct, removing one component must leave 1/4 of
the accuracy, removing two 1/16, and shuffling the frames 1/2 (movements come in
pairs that only differ in their direction).
"""

from pathlib import Path

import cv2
import numpy as np

from src.data.index import ClipRecord
from src.data.skeleton import N_BODY, N_HAND, N_JOINTS, RIGHT_HAND

N_OPTIONS = 4
# Extended fingers of each handshape (thumb to little finger)
HANDSHAPES = (
    (1, 1, 1, 1, 1),
    (0, 0, 0, 0, 0),
    (0, 1, 1, 0, 0),
    (1, 0, 0, 0, 1),
)
# In shoulder widths from the center of the shoulders (y grows downwards)
LOCATIONS = ((-0.1, -0.75), (-0.9, -0.1), (0.0, 0.35), (-0.5, 1.0))
DIRECTIONS = ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))
AMPLITUDE = 0.3
BODY_POINTS = (
    (0.0, -0.8),
    (0.5, 0.0),
    (-0.5, 0.0),
    (0.65, 0.7),
    (-0.75, 0.6),
    (0.6, 1.3),
    (0.0, 0.0),  # right wrist, replaced by the position of the hand
)


def decompose(label: int) -> tuple[int, int, int]:
    """Obtains the components of a synthetic class.

    Args:
        label: Class index, from 0 to 63.

    Returns:
        Index of the handshape, the location and the movement.
    """

    return label // N_OPTIONS**2, label // N_OPTIONS % N_OPTIONS, label % N_OPTIONS


def _hand(handshape: int) -> np.ndarray:
    """Draws the 21 joints of a hand with the wrist at the origin.

    Args:
        handshape: Index of the handshape.

    Returns:
        Coordinates in shoulder widths. Dimensions: [21, 2].
    """

    joints = [np.zeros(2)]
    for finger, extended in enumerate(HANDSHAPES[handshape]):
        angle = np.deg2rad(-150 + 30 * finger)
        direction = np.array([np.cos(angle), np.sin(angle)])
        reach = 0.09 if extended else 0.015
        joints += [direction * (0.2 + reach * step) for step in range(4)]
    return np.array(joints)


def synthetic_joints(record: ClipRecord, n_frames: int) -> np.ndarray:
    """Generates the raw joints of a clip, with noise and missing detections.

    Args:
        record: Identity of the clip. Its signer changes the size and position.
        n_frames: Number of frames.

    Returns:
        Coordinates in fractions of the image. Dimensions: [n_frames, N_JOINTS, 2].
    """

    signer = np.random.default_rng(record.signer)
    width, shift = signer.uniform(0.2, 0.26), signer.uniform(-0.03, 0.03, 2)
    rng = np.random.default_rng(record.seed)
    handshape, location, movement = decompose(record.label)

    # Symmetric around the middle frame, so its position reveals no direction
    phase = np.linspace(-1, 1, n_frames)[:, None]
    phase = phase - phase[n_frames // 2]
    path = np.array(LOCATIONS[location]) + rng.normal(0, 0.05, 2)
    path = path + phase * AMPLITUDE * np.array(DIRECTIONS[movement])

    joints = np.full((n_frames, N_JOINTS, 2), np.nan)
    joints[:, :N_BODY] = BODY_POINTS
    joints[:, N_BODY - 1] = path
    joints[:, RIGHT_HAND] = path[:, None] + _hand(handshape)
    joints += rng.normal(0, 0.01, joints.shape)
    joints[rng.random(n_frames) < 0.1, RIGHT_HAND] = np.nan
    return (joints * width + np.array([0.5, 0.45]) + shift).astype(np.float32)


def draw_frames(joints: np.ndarray, size: int) -> np.ndarray:
    """Draws a simple figure with the given joints.

    Args:
        joints: Raw joints in fractions of the image. Dimensions: [T, N_JOINTS, 2].
        size: Side of the frames in pixels.

    Returns:
        RGB frames. Dimensions: [T, size, size, 3].
    """

    frames = np.full((len(joints), size, size, 3), 225, dtype=np.uint8)
    for frame, points in zip(frames, joints * size):
        body = np.round(points[:N_BODY]).astype(int).tolist()
        for start, end in ((1, 2), (1, 3), (3, 5), (2, 4), (4, 6)):
            cv2.line(frame, body[start], body[end], (40, 40, 40), size // 18)
        cv2.circle(frame, body[0], size // 12, (205, 160, 130), -1)
        if np.isnan(points[RIGHT_HAND]).any():
            continue
        hand = np.round(points[RIGHT_HAND]).astype(int).tolist()
        palm = np.array([hand[0]] + hand[1:N_HAND:4], np.int32)
        cv2.fillConvexPoly(frame, palm, (20, 160, 60))
        for finger in range(5):
            tip = hand[4 * finger + 4]
            cv2.line(frame, hand[4 * finger + 1], tip, (20, 160, 60), size // 45)
    return frames


def generate_dataset(
    folder: Path, records: list[ClipRecord], n_frames: int, clip_size: int | None
) -> None:
    """Saves a synthetic dataset with the same format as the extracted one.

    Args:
        folder: Output folder.
        records: Clips to generate.
        n_frames: Number of frames per clip.
        clip_size: Side of the RGB frames, or None to save only the keypoints.
    """

    folder.mkdir(parents=True, exist_ok=True)
    for record in records:
        joints = synthetic_joints(record, n_frames)
        np.savez(folder / f"{record.stem}.npz", joints=joints)
        if clip_size is not None:
            frames = draw_frames(joints, clip_size)
            np.save(folder / f"{record.stem}_frames.npy", frames)
