"""Script to remove components of a sign from its RGB frames."""

import cv2
import numpy as np

from src.ablation.components import Condition
from src.ablation.keypoints import frame_order
from src.config import VideoAblationConfig
from src.data.skeleton import HANDS, PALM, Skeleton, shoulder_frame

# Horizontal position of each hand when the location is removed (left, right). The
# signer faces the camera, so their right hand is drawn on the left of the image.
SLOTS = (0.73, 0.27)


def _square_mask(size: int, center: np.ndarray, side: float) -> np.ndarray:
    """Draws a filled square.

    Args:
        size: Side of the image in pixels.
        center: Center of the square in pixels. Dimensions: [2].
        side: Side of the square in pixels.

    Returns:
        Boolean mask. Dimensions: [size, size].
    """

    low = np.clip(np.round(center - side / 2), 0, size).astype(int)
    high = np.clip(np.round(center + side / 2), 0, size).astype(int)
    mask = np.zeros((size, size), dtype=bool)
    mask[low[1] : high[1], low[0] : high[0]] = True
    return mask


def _hand_mask(size: int, points: np.ndarray, margin: float) -> np.ndarray:
    """Draws the convex hull of a hand, so the face behind it is left out.

    Args:
        size: Side of the image in pixels.
        points: Hand joints in pixels. Dimensions: [21, 2].
        margin: Extra border in pixels.

    Returns:
        Boolean mask. Dimensions: [size, size].
    """

    mask = np.zeros((size, size), dtype=np.uint8)
    hull = cv2.convexHull(np.round(points).astype(np.int32))
    cv2.fillConvexPoly(mask, hull, 1)
    kernel = np.ones((2 * round(margin) + 1,) * 2, dtype=np.uint8)
    return cv2.dilate(mask, kernel).astype(bool)


def _shift(image: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Translates an image, filling the uncovered area with zeros.

    Args:
        image: Image or mask. Dimensions: [S, S] or [S, S, 3].
        offset: Horizontal and vertical translation in pixels. Dimensions: [2].

    Returns:
        Translated image.
    """

    matrix = np.array([[1, 0, round(offset[0])], [0, 1, round(offset[1])]], np.float32)
    size = image.shape[0]
    return cv2.warpAffine(image, matrix, (size, size), flags=cv2.INTER_NEAREST)


def _copy_hand(
    output: np.ndarray, source: np.ndarray, points: np.ndarray, move: np.ndarray
) -> None:
    """Copies the pixels of a hand to another place of every frame.

    Args:
        output: Frames to modify in place. Dimensions: [T, S, S, 3].
        source: Frames where the hand is read. Dimensions: [T, S, S, 3].
        points: Hand joints in pixels. Dimensions: [T, 21, 2].
        move: Horizontal and vertical translation, and border around the hand, all in
            pixels. Dimensions: [3].
    """

    size = source.shape[1]
    for target, frame, joints in zip(output, source, points):
        mask = _hand_mask(size, joints, move[2]).astype(np.uint8)
        mask = _shift(mask, move[:2]).astype(bool)
        target[mask] = _shift(frame, move[:2])[mask]


def ablate_video(
    frames: np.ndarray,
    skeleton: Skeleton,
    condition: Condition,
    seed: int,
    settings: VideoAblationConfig,
) -> np.ndarray:
    """Applies to the pixels the same edits as `ablate_keypoints`.

    - Movement: every frame is replaced by the middle one.
    - Location: only the hands are kept, on a black background, and their paths are
      centered at a fixed point of the image.
    - Handshape: a gray square of constant size covers each hand.

    Args:
        frames: RGB frames. Dimensions: [T, S, S, 3].
        skeleton: Clean skeleton, in fractions of the image side.
        condition: Components to keep.
        seed: Seed of the clip.
        settings: Sizes of the edits, in shoulder widths.

    Returns:
        New frames with the same dimensions.
    """

    order = frame_order(len(frames), condition, seed)
    source = frames[order]
    if condition.location and condition.handshape:
        return source

    size = frames.shape[1]
    unit = shoulder_frame(skeleton.joints)[1] * size
    output = source.copy() if condition.location else np.zeros_like(source)

    for hand, present, slot in zip(HANDS, skeleton.present, SLOTS):
        if not present:
            continue
        points = skeleton.joints[order][:, hand] * size
        centers = points[:, PALM].mean(axis=1)
        offset = np.zeros(2)
        if not condition.location:
            offset = np.array([slot, 0.5]) * size - centers.mean(axis=0)

        if condition.handshape:
            move = np.array([*offset, settings.hand_mask_margin * unit])
            _copy_hand(output, source, points, move)
        else:
            side = settings.hand_box_side * unit
            for target, center in zip(output, centers + offset):
                target[_square_mask(size, center, side)] = settings.fill_value

    return output
